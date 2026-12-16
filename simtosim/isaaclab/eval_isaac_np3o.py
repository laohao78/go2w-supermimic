"""Same-protocol A/B evaluation of the DDT_Lab NP3O D1 policy on our D1 courses.

NP3O policy: DDT_Lab `DDT-Velocity-Rough-D1-NP3O-v0`
(run logs/np3o/d1_rough/2026-11-14_13-57-54, model_5500.pt, exported
TorchScript `policy.pt`).  Unlike our SuperMimic policy this keeps DDT_Lab's
native action/observation contract:

* actions (16, per-leg interleaved):
  ``[FL_hip, FL_thigh, FL_calf, FL_foot, FR..., RL..., RR...]``
  legs: target = default + 0.25 * a; wheels: target vel = 0 + 5.0 * a
* policy obs (57 x 10, oldest first):
  ang_vel*0.25 | gravity | cmd*(2,2,0.25) | (dof_pos-default, wheels 0, 16 interleaved)
  | dof_vel*0.05 (16) | last_action (16)
* exported policy: nn_input0 = current frame (N,57),
  nn_input1 = 10-frame history ending at the previous frame (N,10,57).

Terrain, commands, spawn randomisation, success criteria, and simulation
protocol match ``eval_isaac_d1.py`` (our SuperMimic policy); each policy keeps
its own training-consistent actuators/actions/wrapper.

Run:
  /workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_np3o.py \
    --headless --task DDT-Velocity-Rough-D1-NP3O-Play-v0 \
    --terrain-kind flat --vx 0.5 --vy 0.2 --yaw 0.3 --seconds 10
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CLASSIC_ASSETS = ROOT / "simtosim/outputs/isaac/classic_assets"
CLASSIC_ASSETS = ROOT / "simtosim/outputs/isaac/classic_assets"
for p in (str(HERE), str(HERE.parent)):
  if p not in sys.path:
    sys.path.insert(0, p)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str,
                    default="DDT-Velocity-Rough-D1-NP3O-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--policy", type=str,
                    default="/root/gpufree-data/DDT_Lab/deploy/"
                            "D1_Rough_2026-11-14_13-57-54/exported/policy.pt")
parser.add_argument("--terrain-kind", type=str, default="flat",
                    choices=("flat", "up", "down", "platform", "slope", "rubble", "rough"))
parser.add_argument("--rough-max-difficulty", type=float, default=0.2,
                    help="Native Isaac Lab ROUGH_TERRAINS_CFG difficulty range (0, max)")
parser.add_argument("--video", type=str, default=None,
                    help="Write a chase-cam mp4 (use with --headless --enable_cameras)")
parser.add_argument("--video-width", type=int, default=960)
parser.add_argument("--video-height", type=int, default=720)
parser.add_argument("--video-fps", type=int, default=50)
parser.add_argument("--terrain-level", type=int, default=0, choices=range(6))
parser.add_argument("--tread", type=float, default=0.30)
parser.add_argument("--vx", type=float, default=0.0)
parser.add_argument("--vy", type=float, default=0.0)
parser.add_argument("--yaw", type=float, default=0.0)
parser.add_argument("--seconds", type=float, default=30.0)
parser.add_argument("--spawn-rand", type=float, default=0.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--trace", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # noqa: E402
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg  # noqa: E402

import ddt_lab.tasks  # noqa: F401,E402  registers DDT tasks
from d1_terrain_isaac import D1CourseSubTerrainCfg, reset_course_counter  # noqa: E402
from terrain_d1 import spawn_height as d1_spawn_height  # noqa: E402


def build_env_cfg(args):
  spec = gym.spec(args.task)
  entry = spec.kwargs["env_cfg_entry_point"]
  cfg = entry() if callable(entry) else entry
  cfg.scene.num_envs = int(args.num_envs)
  cfg.sim.device = args.device if args.device is not None else "cuda:0"
  if hasattr(cfg, "seed"):
    cfg.seed = int(args.seed)

  kind, level = args.terrain_kind, int(args.terrain_level)
  # Classic Isaac Lab look for GUI/video runs (local Shingles_01 asset).
  look = ((not getattr(args, "headless", False))
          or bool(getattr(args, "video", None)))
  shingles_mdl = CLASSIC_ASSETS / "Shingles_01.mdl"
  if look and shingles_mdl.exists():
    classic_visual = sim_utils.MdlFileCfg(mdl_path=str(shingles_mdl), project_uvw=True)
  elif look:
    classic_visual = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.35), roughness=0.6)
  else:
    classic_visual = None
  spawn_z = 0.60 if kind == "rough" else float(d1_spawn_height(kind, level))
  cfg.scene.robot.init_state.pos = (0.0, 0.0, spawn_z)
  # No actuator delay, matching eval_isaac_d1.py's protocol.
  legs_act = cfg.scene.robot.actuators.get("legs")
  if legs_act is not None and hasattr(legs_act, "min_delay"):
    legs_act.min_delay = 0
    legs_act.max_delay = 0

  # Fixed body-frame command (heading controller off, no standing envs).
  cmd = cfg.commands.base_velocity
  cmd.ranges.lin_vel_x = (float(args.vx), float(args.vx))
  cmd.ranges.lin_vel_y = (float(args.vy), float(args.vy))
  cmd.ranges.ang_vel_z = (float(args.yaw), float(args.yaw))
  cmd.ranges.heading = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.heading_command = False
  cmd.resampling_time_range = (1.0e9, 1.0e9)
  cmd.debug_vis = bool(look)        # green = command xy, blue = actual xy (GUI/video)

  # No automatic reset during the rollout.
  cfg.episode_length_s = 1.0e9
  for name in list(vars(cfg.terminations)):
    if name != "time_out":
      setattr(cfg.terminations, name, None)
  if hasattr(cfg, "curriculum") and cfg.curriculum is not None:
    for name in list(vars(cfg.curriculum)):
      setattr(cfg.curriculum, name, None)

  # Keep only reset + material events, fixed to the same protocol as eval_isaac_d1.
  ev = cfg.events
  keep = ("physics_material", "reset_base", "reset_robot_joints")
  for name in list(vars(ev)):
    if name not in keep and getattr(ev, name) is not None:
      setattr(ev, name, None)
  if getattr(ev, "physics_material", None) is not None:
    ev.physics_material.params["static_friction_range"] = (1.0, 1.0)
    ev.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
    ev.physics_material.params["restitution_range"] = (0.0, 0.0)
  r = float(args.spawn_rand)
  if r == 0.0:
    x_range = y_range = yaw_range = (0.0, 0.0)
  else:
    x_range = y_range = (-r, r)
    yaw_range = (-0.8 * r, 0.8 * r)
  ev.reset_base.params["pose_range"] = {
    "x": x_range, "y": y_range, "z": (0.0, 0.0),
    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": yaw_range}
  ev.reset_base.params["velocity_range"] = {
    k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
  ev.reset_robot_joints.params["position_range"] = (1.0, 1.0)
  ev.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

  # Evaluation only: drop rewards and non-policy observation groups.
  cfg.rewards = None
  cfg.observations.critic = None
  if hasattr(cfg.observations, "priv"):
    cfg.observations.priv = None
  if hasattr(cfg.observations, "scanner"):
    cfg.observations.scanner = None
  cfg.observations.policy.enable_corruption = False
  cfg.scene.height_scanner = None
  if hasattr(cfg.scene, "contact_forces"):
    cfg.scene.contact_forces = None

  # Terrain: flat plane, native Isaac Lab rough terrain, or our D1 v7 courses.
  if kind == "rough":
    n = max(1, int(args.num_envs))
    cfg.scene.terrain = TerrainImporterCfg(
      prim_path="/World/ground",
      terrain_type="generator",
      terrain_generator=ROUGH_TERRAINS_CFG.replace(
        seed=int(args.seed), curriculum=True, use_cache=False,
        num_rows=5, num_cols=n,
        difficulty_range=(0.0, float(args.rough_max_difficulty)),
      ),
      max_init_terrain_level=0,
      collision_group=-1,
      physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply", restitution_combine_mode="multiply",
        static_friction=1.0, dynamic_friction=1.0),
      visual_material=classic_visual,
      debug_vis=False,
    )
  elif kind != "flat":
    n = max(1, int(args.num_envs))
    cfg.scene.terrain = TerrainImporterCfg(
      prim_path="/World/ground",
      terrain_type="generator",
      terrain_generator=TerrainGeneratorCfg(
        seed=int(args.seed), curriculum=False, size=(16.0, 16.0),
        num_rows=1, num_cols=n,
        difficulty_range=(level / 5.0, level / 5.0),
        sub_terrains={"d1course": D1CourseSubTerrainCfg(
          kind=kind, tread=float(args.tread), proportion=1.0)},
        use_cache=False, color_scheme="none",
      ),
      max_init_terrain_level=0,
      collision_group=-1,
      physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply", restitution_combine_mode="multiply",
        static_friction=1.0, dynamic_friction=1.0),
      visual_material=classic_visual,
      debug_vis=False,
    )
  else:
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    if look:
      cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.75, 0.75, 0.75), roughness=0.6)
  return cfg


def main():
  kind, level = args_cli.terrain_kind, int(args_cli.terrain_level)
  print(f"[INFO] NP3O policy={args_cli.policy} task={args_cli.task} "
        f"terrain={kind} L{level} num_envs={args_cli.num_envs} "
        f"cmd=({args_cli.vx},{args_cli.vy},{args_cli.yaw}) "
        f"spawn_rand={args_cli.spawn_rand}", flush=True)

  env_cfg = build_env_cfg(args_cli)
  reset_course_counter()
  env = gym.make(args_cli.task, cfg=env_cfg)
  base = env.unwrapped
  device = base.device
  robot = base.scene["robot"]

  policy = torch.jit.load(args_cli.policy, map_location=device).eval()
  obs_dict, _ = env.reset()
  obs_pol = obs_dict["policy"]
  print(f"[INFO] policy obs shape={tuple(obs_pol.shape)} "
        f"action shape={tuple(base.action_manager.action.shape)} "
        f"default leg pos="
        f"{robot.data.default_joint_pos[0].detach().cpu().numpy().round(3).tolist()}",
        flush=True)
  if obs_pol.ndim != 3 or obs_pol.shape[-1] != 57:
    raise RuntimeError(f"Unexpected NP3O policy obs shape {tuple(obs_pol.shape)}")
  num_envs = base.num_envs
  if num_envs != 1 and kind == "flat":
    raise RuntimeError("flat eval expects num_envs=1")

  # Exported contract: current frame + 10-frame history ending at t-1.
  # On reset the history is filled with the first frame (like CircularBuffer /
  # the ROS deployment runtime).
  current = obs_pol[:, -1, :]
  hist_buf = current.unsqueeze(1).repeat(1, 10, 1)
  if args_cli.trace:
    print(f"[TRACE] first obs shape={tuple(current.shape)} "
          f"absmax={float(current.abs().max()):.3f}", flush=True)

  dt = base.step_dt
  max_steps = int(round(args_cli.seconds / dt))
  cam_sensor = None
  ffmpeg_proc = None
  video_frames = 0
  if args_cli.video:
    if not getattr(args_cli, "enable_cameras", False):
      raise RuntimeError("--video requires --enable_cameras")
    from isaaclab.sensors.camera import Camera, CameraCfg
    import subprocess
    cam_sensor = Camera(CameraCfg(
      prim_path="/World/chase_camera",
      update_period=0.0,
      height=int(args_cli.video_height), width=int(args_cli.video_width),
      data_types=["rgb"],
      spawn=sim_utils.PinholeCameraCfg(
        focal_length=18.0, focus_distance=400.0,
        horizontal_aperture=20.955, clipping_range=(0.05, 200.0)),
    ))
    if not cam_sensor.is_initialized:
      cam_sensor._initialize_callback(None)
    video_path = Path(args_cli.video)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_proc = subprocess.Popen(
      ["ffmpeg", "-y", "-loglevel", "error",
       "-f", "rawvideo", "-pix_fmt", "rgb24",
       "-s", f"{int(args_cli.video_width)}x{int(args_cli.video_height)}",
       "-r", str(int(args_cli.video_fps)), "-i", "-",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
       str(video_path)],
      stdin=subprocess.PIPE)

  def set_video_camera():
    p = robot.data.root_pos_w[0].detach().cpu().numpy()
    q = robot.data.root_quat_w[0].detach().cpu().numpy()
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]),
                     1 - 2 * (q[2] ** 2 + q[3] ** 2))
    elev = math.radians(25.0)
    d = 3.2
    eye = (float(p[0] - d * math.cos(elev) * math.cos(yaw)),
           float(p[1] - d * math.cos(elev) * math.sin(yaw)),
           float(p[2] + d * math.sin(elev)))
    target = (float(p[0]), float(p[1]), float(p[2] + 0.1))
    cam_sensor.set_world_poses_from_view(
      torch.tensor([eye], device=device, dtype=torch.float32),
      torch.tensor([target], device=device, dtype=torch.float32))
  outcomes = [None] * num_envs
  outcome_step = [None] * num_envs
  outcome_x = [None] * num_envs
  vel_samples = []
  tilt_limit = 1.2217304763960306
  started = time.monotonic()
  step = 0
  with torch.inference_mode():
    for step in range(max_steps):
      action = policy(current, hist_buf)
      if not torch.isfinite(action).all():
        raise RuntimeError("Non-finite NP3O policy action")
      if cam_sensor is not None:
        set_video_camera()
      out = env.step(action)
      obs_pol = out[0]["policy"]
      prev_current = current
      current = obs_pol[:, -1, :]
      hist_buf = torch.cat((hist_buf[:, 1:, :], prev_current.unsqueeze(1)), dim=1)
      step_idx = step + 1
      if cam_sensor is not None:
        cam_sensor.update(dt=float(dt))
        frame = cam_sensor.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
        ffmpeg_proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        video_frames += 1

      off = robot.data.root_pos_w - base.scene.env_origins
      lin = robot.data.root_lin_vel_b
      ang = robot.data.root_ang_vel_b
      gz = robot.data.projected_gravity_b[:, 2]
      if args_cli.trace and (step % 25 == 0 or step == max_steps - 1):
        print(f"[TRACE] i={step:4d} t={step * dt:5.2f}s "
              f"off=({float(off[0,0]):+.2f},{float(off[0,1]):+.2f}) "
              f"z={float(off[0,2]):+.2f} lin=({float(lin[0,0]):+.2f},{float(lin[0,1]):+.2f}) "
              f"wz={float(ang[0,2]):+.2f}", flush=True)
      if kind in ("flat", "rough"):
        vel_samples.append(
          torch.stack((lin[:, 0], lin[:, 1], ang[:, 2]), -1).detach().cpu())
        if kind == "rough":
          tilt = torch.acos((-gz).clamp(-1.0, 1.0))
          for e in range(num_envs):
            if outcomes[e] is None and bool(tilt[e] > tilt_limit):
              outcomes[e] = "fall"
              outcome_step[e] = step_idx
              outcome_x[e] = float(off[e, 0])
      else:
        tilt = torch.acos((-gz).clamp(-1.0, 1.0))
        x = off[:, 0]
        y = off[:, 1]
        done = (x > 5.4) | (x < -0.65) | (y.abs() > 2.7) | (tilt > tilt_limit)
        for e in range(num_envs):
          if outcomes[e] is None and bool(done[e]):
            if bool(tilt[e] > tilt_limit):
              outcomes[e] = "fall"
            elif bool(y[e].abs() > 2.7):
              outcomes[e] = "lateral"
            elif bool(x[e] > 5.4):
              outcomes[e] = "success"
            else:
              outcomes[e] = "back"
            outcome_step[e] = step_idx
            outcome_x[e] = float(off[e, 0])
        if all(o is not None for o in outcomes):
          break

  off = (robot.data.root_pos_w - base.scene.env_origins).detach().cpu().numpy()
  summary = {
    "engine": "isaaclab", "policy": "np3o_d1_rough_5500",
    "terrain": kind, "level": level, "tread": float(args_cli.tread),
    "num_envs": num_envs, "seconds": args_cli.seconds,
    "cmd": [args_cli.vx, args_cli.vy, args_cli.yaw],
    "steps": step_idx, "wall_s": round(time.monotonic() - started, 2),
  }
  if kind in ("flat", "rough"):
    arr = torch.cat(vel_samples, 0).numpy()
    skip_rows = 100 * num_envs
    if len(arr) > skip_rows + 20 * num_envs:
      arr = arr[skip_rows:]
    actual = arr.mean(0)
    err = np.abs(arr - np.asarray(summary["cmd"], dtype=np.float32)).mean(0)
    summary.update({
      "actual_vx": round(float(actual[0]), 3), "actual_vy": round(float(actual[1]), 3),
      "actual_wz": round(float(actual[2]), 3),
      "err_vx": round(float(err[0]), 3), "err_vy": round(float(err[1]), 3),
      "err_wz": round(float(err[2]), 3),
    })
    if kind == "rough":
      fall_n = outcomes.count("fall")
      fall_times = [outcome_step[e] * dt for e in range(num_envs)
                    if outcomes[e] == "fall"]
      summary.update({
        "rough_max_difficulty": float(args_cli.rough_max_difficulty),
        "survived": num_envs - fall_n, "fall": fall_n,
        "mean_fall_t": round(float(np.mean(fall_times)), 2) if fall_times else None,
        "mean_x": round(float(off[:, 0].mean()), 2),
      })
  else:
    for e in range(num_envs):
      if outcomes[e] is None:
        outcomes[e] = "timeout"
        outcome_x[e] = float(off[e, 0])
    res = outcomes
    times = [outcome_step[e] * dt for e in range(num_envs) if res[e] == "success"]
    summary.update({
      "success": res.count("success"), "lateral": res.count("lateral"),
      "back": res.count("back"), "fall": res.count("fall"),
      "timeout": res.count("timeout"),
      "mean_success_t": round(float(np.mean(times)), 2) if times else None,
      "mean_x": round(float(np.mean(outcome_x)), 2),
    })
  if ffmpeg_proc is not None:
    ffmpeg_proc.stdin.close()
    ffmpeg_proc.wait()
    summary["video"] = str(args_cli.video)
    summary["frames"] = video_frames
  print("ISAAC_RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
  env.close()


if __name__ == "__main__":
  import traceback
  rc = 0
  try:
    main()
  except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    rc = 1
  sys.stdout.flush()
  os._exit(rc)
