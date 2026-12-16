"""Native MuJoCo + ONNX Runtime D1 sim-to-sim / deployment runner.

Independent from mjlab and from the training code: only reads the D1 MJCF
(``go2w_supermimic/robot/d1``) and the exported ONNX (+ json metadata).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from contract_d1 import (  # noqa: E402
  ACTION_DIM, CONTROL_DT, DEFAULT_LEG_POSE, HISTORY, PHYSICS_DT, SPAWN_HEIGHT,
  SUBSTEPS, LEG_JOINT_NAMES, WHEEL_JOINT_NAMES, D1Observation, leg_targets, wheel_targets,
)
from terrain_d1 import (  # noqa: E402
  BACK_LIMIT_X, COURSE_EXIT_X, GROUND_HALF_X, GROUND_HALF_Y, KINDS, LATERAL_LIMIT_Y,
  STEP_HEIGHTS, course_boxes, spawn_height,
)

ROBOT_XML = ROOT / "go2w_supermimic/robot/d1/model/robot.xml"
MESH_DIR = ROBOT_XML.parent.parent / "meshes"
DEFAULT_ONNX = ROOT / "logs/d1_v7_tread30_probe/model_60000.onnx"
FALL_LIMIT_ANGLE = 1.2217304763960306   # 70 deg, same as mjlab bad_orientation
TERRAIN_FRICTION = "1 0.005 0.0001"


def build_model(kind="flat", level=0, tread=0.30, seed=0, boxes=None):
  """Build the D1 MJCF with mjlab-equivalent actuators and the course terrain."""
  tree = ET.parse(ROBOT_XML)
  root = tree.getroot()
  compiler = tree.find("compiler")
  if compiler is None:
    compiler = ET.SubElement(root, "compiler")
  compiler.set("meshdir", str(MESH_DIR))

  # Collision geoms: mjlab get_spec sets margin=0; CollisionCfg sets
  # condim/priority/contype (foot condim=3 priority=1, other condim=1 priority=0).
  for geom in tree.findall(".//geom"):
    name = geom.get("name", "")
    if name.endswith("_collision"):
      geom.set("margin", "0")
      geom.set("contype", "1")
      geom.set("conaffinity", "1")
      foot = "_foot_collision" in name
      geom.set("condim", "3" if foot else "1")
      geom.set("priority", "1" if foot else "0")

  # Replace the XML's 16 torque motors with mjlab-equivalent actuators.
  actuator = tree.find("actuator")
  if actuator is None:
    actuator = ET.SubElement(root, "actuator")
  else:
    for child in list(actuator):
      actuator.remove(child)
  for joint in LEG_JOINT_NAMES:
    ET.SubElement(actuator, "position", name=f"leg_{joint}", joint=joint,
                  kp="60", kv="2", ctrllimited="false",
                  forcelimited="true", forcerange="-60 60")
  for joint in WHEEL_JOINT_NAMES:
    ET.SubElement(actuator, "velocity", name=f"wheel_{joint}", joint=joint,
                  kv="0.5", ctrllimited="false",
                  forcelimited="true", forcerange="-12 12")

  # Lighting / visuals for offscreen rendering.
  visual = tree.find("visual")
  if visual is None:
    visual = ET.SubElement(root, "visual")
  offscreen = visual.find("global")
  if offscreen is None:
    offscreen = ET.SubElement(visual, "global")
  offscreen.set("offwidth", "1600")
  offscreen.set("offheight", "1200")
  ET.SubElement(visual, "headlight", ambient=".25 .25 .25", diffuse=".5 .5 .5",
                specular=".1 .1 .1")
  world = tree.find("worldbody")
  ET.SubElement(world, "light", name="scene_sun", directional="true", pos="0 0 8",
                dir="-.3 -.4 -1", ambient=".15 .15 .15", diffuse=".45 .45 .45",
                specular=".1 .1 .1", castshadow="false")

  # Ground + course (exact D1 v7 geometry, muJoCo default terrain friction).
  ET.SubElement(world, "geom", name="ground", type="box", pos="0 0 -0.1",
                size=f"{GROUND_HALF_X} {GROUND_HALF_Y} 0.1",
                friction=TERRAIN_FRICTION, condim="3", priority="0",
                contype="1", conaffinity="1", rgba=".42 .46 .42 1")
  for i, box in enumerate(course_boxes(kind, level, tread=tread, seed=seed) if boxes is None else boxes):
    x, y, z = box["pos"]
    a, b, c = box["size"]
    w, qx, qy, qz = box["quat"]
    ET.SubElement(world, "geom", name=f"course_{i}", type="box",
                  pos=f"{x} {y} {z}", size=f"{a / 2} {b / 2} {c / 2}",
                  quat=f"{w} {qx} {qy} {qz}", friction=TERRAIN_FRICTION,
                  condim="3", priority="0", contype="1", conaffinity="1",
                  rgba=".48 .48 .42 1")

  model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
  model.opt.timestep = PHYSICS_DT
  model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  model.opt.impratio = 10.0
  model.opt.iterations = 10
  model.opt.ls_iterations = 20
  model.opt.ccd_iterations = 50
  return model


class D1Sim:
  """Closed-loop native MuJoCo rollout of the exported D1 ONNX actor."""

  def __init__(self, onnx=DEFAULT_ONNX, kind="flat", level=0, command=(0.0, 0.0, 0.0),
               tread=None, seed=0, session=None, boxes=None):
    self.onnx = Path(onnx)
    self.meta = json.loads(self.onnx.with_suffix(".json").read_text())
    config = self.meta.get("config") or {}
    if tread is None:
      tread = config.get("stair_tread")
      if tread is None:
        tread = 0.30 if config.get("terrain_revision", 1) >= 4 else 0.45
    self.tread = float(tread)
    self.history = int(self.meta.get("history", HISTORY))
    if self.history != HISTORY:
      raise ValueError(f"Expected history={HISTORY}, got {self.history}")
    self.kind, self.level, self.seed = kind, int(level), int(seed)
    self.command = np.asarray(command, dtype=np.float32)
    self.session = session
    self.model = build_model(kind, self.level, self.tread, self.seed, boxes=boxes)
    self.data = mujoco.MjData(self.model)
    leg_joint_ids = np.array([self.model.joint(n).id for n in LEG_JOINT_NAMES])
    wheel_joint_ids = np.array([self.model.joint(n).id for n in WHEEL_JOINT_NAMES])
    self.qidx_leg = np.asarray(self.model.jnt_qposadr[leg_joint_ids])
    self.vidx_leg = np.asarray(self.model.jnt_dofadr[leg_joint_ids])
    self.qidx_wheel = np.asarray(self.model.jnt_qposadr[wheel_joint_ids])
    self.act_leg = np.array([self.model.actuator(f"leg_{n}").id for n in LEG_JOINT_NAMES])
    self.act_wheel = np.array([self.model.actuator(f"wheel_{n}").id for n in WHEEL_JOINT_NAMES])
    self.base_body = self.model.body("base_link").id
    self.hist = D1Observation(self.history)
    self.reset()

  def load_session(self):
    if self.session is None:
      import onnxruntime as ort
      self.session = ort.InferenceSession(str(self.onnx), providers=["CPUExecutionProvider"])
    return self.session

  def reset(self, x=0.0, y=0.0, yaw=0.0):
    self.spawn_xy = (float(x), float(y))
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[0:3] = (float(x), float(y), spawn_height(self.kind, self.level))
    self.data.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    self.data.qpos[self.qidx_leg] = DEFAULT_LEG_POSE
    self.data.qpos[self.qidx_wheel] = 0.0
    self.data.qvel[:] = 0.0
    self.data.ctrl[:] = 0.0
    mujoco.mj_forward(self.model, self.data)
    self.hist.reset()
    self.steps = 0

  def state(self):
    d = self.data
    rot = d.xmat[self.base_body].reshape(3, 3)
    quat = d.qpos[3:7]
    w, qx, qy, qz = (float(v) for v in quat)
    heading = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    lin_body = rot.T @ d.qvel[:3]
    ang_body = d.qvel[3:6].copy()
    gravity = rot.T @ np.array([0.0, 0.0, -1.0])
    return {
      "pos": d.qpos[:3].copy(),
      "lin_vel_b": lin_body,
      "ang_vel_b": ang_body,
      "gravity_b": gravity,
      "heading": heading,
    }

  def observe(self):
    s = self.state()
    joint_pos_rel = self.data.qpos[self.qidx_leg] - DEFAULT_LEG_POSE
    joint_vel = self.data.qvel[self.vidx_leg]
    return self.hist.observe(s["ang_vel_b"], s["gravity_b"], joint_pos_rel,
                             joint_vel, self.command)

  def act(self):
    session = self.load_session()
    obs = self.observe()
    action = session.run(["action"], {"proprioception": obs[None, :]})[0][0]
    action = np.asarray(action, dtype=np.float32)
    if not np.isfinite(action).all():
      raise RuntimeError("Non-finite policy action")
    self.hist.set_action(action)
    self.data.ctrl[self.act_leg] = leg_targets(action)
    self.data.ctrl[self.act_wheel] = wheel_targets(action)
    for _ in range(SUBSTEPS):
      mujoco.mj_step(self.model, self.data)
    mujoco.mj_forward(self.model, self.data)
    self.steps += 1
    return action

  def outcome(self):
    """Course status using the training course_exit / fall criteria."""
    s = self.state()
    x = float(s["pos"][0]) - self.spawn_xy[0]
    y = float(s["pos"][1]) - self.spawn_xy[1]
    tilt = math.acos(max(-1.0, min(1.0, -float(s["gravity_b"][2]))))
    if tilt > FALL_LIMIT_ANGLE:
      return "fall"
    if self.kind != "flat":
      if abs(y) > LATERAL_LIMIT_Y:
        return "lateral"
      if x > COURSE_EXIT_X:
        return "success"
      if x < BACK_LIMIT_X:
        return "back"
    return None


def _overlay(frame, text, font):
  if font is None:
    return frame
  from PIL import Image, ImageDraw
  im = Image.fromarray(frame)
  draw = ImageDraw.Draw(im)
  draw.text((18, 16), text, font=font, fill=(0, 0, 0))
  draw.text((17, 15), text, font=font, fill=(255, 255, 255))
  return np.asarray(im)


def _make_font():
  try:
    from PIL import ImageFont
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
  except Exception:
    return None


def run_episode(sim, seconds=30.0, video=None, width=960, height=720, fps=50,
                stop_on_outcome=True, renderer=None, chase=True):
  """Run one control loop; return a summary dict and (optionally) write a video."""
  frames = []
  if video is not None and renderer is None:
    renderer = mujoco.Renderer(sim.model, height=height, width=width)
  cam = None
  font = _make_font() if video is not None else None
  if renderer is not None:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(sim.model, cam)
  steps = int(round(seconds / CONTROL_DT))
  render_every = max(1, round(50 / max(1, fps)))
  vel_samples = []
  outcome = None
  try:
    for i in range(steps):
      sim.act()
      s = sim.state()
      if sim.kind == "flat":
        vel_samples.append((float(s["lin_vel_b"][0]), float(s["lin_vel_b"][1]),
                            float(s["ang_vel_b"][2])))
      outcome = sim.outcome()
      if renderer is not None and i % render_every == 0:
        if chase:
          cam.lookat[:] = s["pos"]
          cam.azimuth = (-math.degrees(s["heading"])) % 360.0
          cam.elevation = -12.0
          cam.distance = 3.2
        renderer.update_scene(sim.data, camera=cam)
        frame = renderer.render()
        if font is not None:
          x, y = float(s["pos"][0]), float(s["pos"][1])
          text = (f"D1 native MuJoCo | {sim.kind} L{sim.level} | "
                  f"cmd vx={sim.command[0]:.2f} vy={sim.command[1]:.2f} wz={sim.command[2]:.2f} | "
                  f"x={x:.2f} t={i * CONTROL_DT:.1f}s")
          frame = _overlay(frame, text, font)
        frames.append(frame)
      if stop_on_outcome and outcome is not None:
        break
  finally:
    if renderer is not None and video is not None:
      renderer.close()
  if video is not None:
    import mediapy
    video = Path(video)
    video.parent.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(str(video), frames, fps=fps)
  s = sim.state()
  summary = {
    "kind": sim.kind, "level": sim.level, "cmd": [float(v) for v in sim.command],
    "result": outcome or ("done" if sim.kind == "flat" else "timeout"),
    "steps": sim.steps, "time": round(sim.steps * CONTROL_DT, 2),
    "x": round(float(s["pos"][0]), 3), "y": round(float(s["pos"][1]), 3),
    "z": round(float(s["pos"][2]), 3),
  }
  if vel_samples:
    arr = np.asarray(vel_samples[100:] if len(vel_samples) > 120 else vel_samples)
    actual = arr.mean(0)
    err = np.abs(arr - np.asarray([sim.command[0], sim.command[1], sim.command[2]])).mean(0)
    summary.update({
      "actual_vx": round(float(actual[0]), 3), "actual_vy": round(float(actual[1]), 3),
      "actual_wz": round(float(actual[2]), 3),
      "err_vx": round(float(err[0]), 3), "err_vy": round(float(err[1]), 3),
      "err_wz": round(float(err[2]), 3),
    })
  if video is not None:
    summary["video"] = str(video)
    summary["frames"] = len(frames)
  return summary


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
  p.add_argument("--terrain-kind", choices=KINDS, default="flat")
  p.add_argument("--terrain-level", type=int, choices=range(6), default=0)
  p.add_argument("--vx", type=float, default=0.4)
  p.add_argument("--vy", type=float, default=0.0)
  p.add_argument("--yaw", type=float, default=0.0)
  p.add_argument("--seconds", type=float, default=30.0)
  p.add_argument("--steps", type=int, default=0, help="Override seconds with control steps")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--tread", type=float, default=None)
  p.add_argument("--video", type=Path, default=None)
  p.add_argument("--width", type=int, default=960)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--fps", type=int, default=50)
  p.add_argument("--headless", action="store_true")
  p.add_argument("--no-stop", action="store_true", help="Keep running after course outcome")
  args = p.parse_args(argv)
  if args.steps > 0:
    args.seconds = args.steps * CONTROL_DT
  sim = D1Sim(args.onnx, args.terrain_kind, args.terrain_level,
              (args.vx, args.vy, args.yaw), tread=args.tread, seed=args.seed)
  started = time.monotonic()
  summary = run_episode(sim, args.seconds, video=args.video, width=args.width,
                        height=args.height, fps=args.fps,
                        stop_on_outcome=not args.no_stop)
  summary["wall_s"] = round(time.monotonic() - started, 2)
  print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
  main()
