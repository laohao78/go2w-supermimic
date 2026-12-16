"""Evaluate the D1 SuperMimic policy in DDT_Lab's Isaac Lab D1 environment.

Run with Isaac Lab's launcher, e.g.:
  /workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_d1.py --headless \
    --task DDT-Velocity-Flat-D1-Play-v0 --terrain-kind flat \
    --vx 0.5 --vy 0.2 --yaw 0.3 --seconds 10

The script replaces DDT_Lab's D1 action/observation contract with our training
contract (hip .25 / thigh .6 / calf .8, wheel 35; 49x5 frame-major-per-term
history), disables training randomisation, and evaluates on the flat plane or on
our exact D1 v7 course geometry (terrain_d1.py) built as an Isaac Lab sub-terrain.

By default the actuators are adjusted to reproduce the mjlab training model
(wheels: tau = 0.5*u - 1.0*v; legs: kd 5.0 / friction 0.589). Pass
--stock-actuators to keep DDT_Lab's stock D1 actuators (wheels tau = 0.5u - 0.5v).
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
ROOT = HERE.parent.parent                      # go2w-supermimic repo
CLASSIC_ASSETS = ROOT / "simtosim/outputs/isaac/classic_assets"
for p in (str(HERE), str(HERE.parent)):
  if p not in sys.path:
    sys.path.insert(0, p)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="DDT-Velocity-Flat-D1-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--checkpoint", type=str,
                    default=str(ROOT / "logs/d1_v7_tread30_probe/model_60000.pt"))
parser.add_argument("--terrain-kind", type=str, default="flat",
                    choices=("flat", "up", "down", "platform", "slope", "rubble", "rough"))
parser.add_argument("--rough-max-difficulty", type=float, default=0.2,
                    help="Native Isaac Lab ROUGH_TERRAINS_CFG difficulty range (0, max)")
parser.add_argument("--terrain-level", type=int, default=0, choices=range(6))
parser.add_argument("--tread", type=float, default=None,
                    help="Stair tread override; default from checkpoint config")
parser.add_argument("--vx", type=float, default=0.0)
parser.add_argument("--vy", type=float, default=0.0)
parser.add_argument("--yaw", type=float, default=0.0)
parser.add_argument("--seconds", type=float, default=30.0)
parser.add_argument("--spawn-rand", type=float, default=0.0,
                    help="Spawn x/y offset (m); yaw offset = 0.8 * this; 0 = deterministic")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--trace", action="store_true")
parser.add_argument("--dump-obs", action="store_true")
parser.add_argument("--video", type=str, default=None,
                    help="Write a chase-cam mp4 (use with --headless --enable_cameras)")
parser.add_argument("--video-width", type=int, default=960)
parser.add_argument("--video-height", type=int, default=720)
parser.add_argument("--video-fps", type=int, default=50)
parser.add_argument("--interactive", action="store_true",
                    help="Live GUI control (all 36 course patches in one world, teleport switch, "
                         "IPC via /tmp/isaac_d1_control.json + status json; use with viewer_panel.py)")
parser.add_argument("--follow-cam", action="store_true",
                    help="Move the GUI viewport camera behind env 0 (use without --headless)")
parser.add_argument("--loop", action="store_true",
                    help="After all envs finish, reset and run again (with --seconds 0 until window closes)")
parser.add_argument("--stock-actuators", action="store_true",
                    help="Use DDT_Lab stock D1 actuators instead of matching the "
                         "mjlab training model (wheels: 0.5u-0.5v instead of 0.5u-v)")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # noqa: E402
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

import ddt_lab.tasks  # noqa: F401  registers DDT tasks  # noqa: E402
import ddt_lab.tasks.manager_based.locomotion.mdp as ddt_mdp  # noqa: E402

from d1_actor import load_actor  # noqa: E402
from d1_contract_isaac import (  # noqa: E402
  D1History, LEG_JOINT_NAMES, WHEEL_JOINT_NAMES, leg_joint_indices, robot_pieces,
)
from d1_terrain_isaac import D1CourseSubTerrainCfg, reset_course_counter  # noqa: E402
from terrain_d1 import KINDS, STEP_HEIGHTS, spawn_height as d1_spawn_height  # noqa: E402


def resolve_tread(checkpoint_path, override):
  if override is not None:
    return float(override)
  ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
  cfg = ckpt.get("config") or {}
  tread = cfg.get("stair_tread")
  if tread is None:
    tread = 0.30 if cfg.get("terrain_revision", 1) >= 4 else 0.45
  return float(tread)


@configclass
class ContractActionsCfg:
  """Our training action contract: [12 legs canonical][4 wheels canonical]."""
  joint_pos: ddt_mdp.JointPositionActionCfg = ddt_mdp.JointPositionActionCfg(
    asset_name="robot", joint_names=list(LEG_JOINT_NAMES),
    scale={".*_hip_joint": 0.25, ".*_thigh_joint": 0.6, ".*_calf_joint": 0.8},
    clip={".*": (-100.0, 100.0)}, use_default_offset=True, preserve_order=True)
  wheel_vel: ddt_mdp.JointVelocityActionCfg = ddt_mdp.JointVelocityActionCfg(
    asset_name="robot", joint_names=list(WHEEL_JOINT_NAMES),
    scale=35.0, clip={".*": (-50.0, 50.0)}, use_default_offset=False,
    preserve_order=True)


def make_contract_actions(wheel_scale, wheel_clip):
  """Build the contract action cfg with the given wheel scale/clip."""
  wheel_joint_pos = ddt_mdp.JointPositionActionCfg(
    asset_name="robot", joint_names=list(LEG_JOINT_NAMES),
    scale={".*_hip_joint": 0.25, ".*_thigh_joint": 0.6, ".*_calf_joint": 0.8},
    clip={".*": (-100.0, 100.0)}, use_default_offset=True, preserve_order=True)
  wheel_vel = ddt_mdp.JointVelocityActionCfg(
    asset_name="robot", joint_names=list(WHEEL_JOINT_NAMES),
    scale=float(wheel_scale), clip={".*": (-float(wheel_clip), float(wheel_clip))},
    use_default_offset=False, preserve_order=True)
  return ContractActionsCfg(joint_pos=wheel_joint_pos, wheel_vel=wheel_vel)


def build_env_cfg(args, tread):
  spec = gym.spec(args.task)
  entry = spec.kwargs["env_cfg_entry_point"]
  cfg = entry() if callable(entry) else entry
  cfg.scene.num_envs = int(args.num_envs)
  cfg.sim.device = args.device if args.device is not None else "cuda:0"
  if hasattr(cfg, "seed"):
    cfg.seed = int(args.seed)

  kind, level = args.terrain_kind, int(args.terrain_level)
  # Classic Isaac Lab look: DDT_Lab's original lights + Shingles_01 ground material.
  gui = ((not getattr(args, "headless", False))
         or bool(getattr(args, "interactive", False)) or bool(getattr(args, "video", None)))
  shingles_mdl = CLASSIC_ASSETS / "Shingles_01.mdl"
  if gui and shingles_mdl.exists():
    classic_visual = sim_utils.MdlFileCfg(
      mdl_path=str(shingles_mdl), project_uvw=True)
  elif gui:
    classic_visual = sim_utils.PreviewSurfaceCfg(
      diffuse_color=(0.35, 0.35, 0.35), roughness=0.6)
  else:
    classic_visual = None
  # Robot starts at the same height as in MuJoCo training (0.46 m; down: +5h).
  spawn_z = 0.60 if kind == "rough" else float(d1_spawn_height(kind, level))
  cfg.scene.robot.init_state.pos = (0.0, 0.0, spawn_z)
  # Remove the 0-8 ms actuator delay so the actuator matches the MuJoCo model.
  legs_act = cfg.scene.robot.actuators.get("legs")
  wheels_act = cfg.scene.robot.actuators.get("wheels")
  if legs_act is not None and hasattr(legs_act, "min_delay"):
    legs_act.min_delay = 0
    legs_act.max_delay = 0

  # mjlab training model (robot.xml + Builtin actuators):
  #   legs : <position kp=60 kv=2> + joint damping 3.0 + frictionloss 0.589
  #          -> kd_total 5.0, friction 0.589 (passive part folded into kd)
  #   wheels: <velocity kv=0.5> + joint damping 0.5
  #          -> tau = 0.5*u - 1.0*v
  # DDT_Lab stock: legs kd=2.0/friction 0.15; wheels implicit damping=0.5
  #          -> tau = 0.5*u - 0.5*v (twice as stiff at speed).
  # For parity, wheels use implicit damping 1.0 with half-scaled target
  # (scale 17.5, clip 25 == 0.5 * clip(35*a, 50)), giving the exact same torque law.
  if args.stock_actuators:
    wheel_scale, wheel_clip = 35.0, 50.0
  else:
    if legs_act is not None:
      legs_act.damping = 5.0
      legs_act.friction = 0.589
    if wheels_act is not None:
      wheels_act.damping = 1.0
    wheel_scale, wheel_clip = 17.5, 25.0

  # Action contract.
  cfg.actions = make_contract_actions(wheel_scale, wheel_clip)

  # Fixed body-frame command.
  cmd = cfg.commands.base_velocity
  cmd.ranges.lin_vel_x = (float(args.vx), float(args.vx))
  cmd.ranges.lin_vel_y = (float(args.vy), float(args.vy))
  cmd.ranges.ang_vel_z = (float(args.yaw), float(args.yaw))
  cmd.ranges.heading = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.heading_command = False
  cmd.resampling_time_range = (1.0e9, 1.0e9)
  cmd.debug_vis = bool(gui)          # green = commanded xy velocity, blue = actual

  # No reset during the rollout; judge success/lateral/fall in this script.
  cfg.episode_length_s = 1.0e9
  cfg.terminations.terrain_out_of_bounds = None
  for name in ("terrain_levels", "command_levels_lin_vel", "command_levels_ang_vel"):
    if hasattr(cfg.curriculum, name):
      setattr(cfg.curriculum, name, None)

  # Disable training randomisation; fix friction to 1.0 (mjlab combined ground/wheel).
  ev = cfg.events
  for name in ("base_external_force_torque", "randomize_actuator_gains",
               "push_robot", "add_base_mass", "add_base_com", "add_base_inertia"):
    if hasattr(ev, name):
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
    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": yaw_range,
  }
  ev.reset_base.params["velocity_range"] = {
    k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
  ev.reset_robot_joints.params["position_range"] = (1.0, 1.0)
  ev.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

  # Not training: rewards are unused and reference the removed height scanner.
  cfg.rewards = None
  # Observations are not used by this script (built from robot.data), drop critic.
  if hasattr(cfg.observations, "critic"):
    cfg.observations.critic = None

  # Terrain: plane for flat; exact D1 v7 course geometry for the other kinds.
  # Interactive mode builds all 6 x 6 patches (rows = level, cols = KINDS) in
  # one world and teleports the robot between them.
  if args.interactive:
    cfg.scene.terrain = TerrainImporterCfg(
      prim_path="/World/ground",
      terrain_type="generator",
      terrain_generator=TerrainGeneratorCfg(
        seed=int(args.seed), curriculum=False, size=(16.0, 16.0),
        num_rows=6, num_cols=6,
        difficulty_range=(0.0, 1.0),
        sub_terrains={"d1course": D1CourseSubTerrainCfg(
          kind="all", tread=float(tread), proportion=1.0)},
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
    cfg.scene.height_scanner = None
  elif kind == "rough":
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
    cfg.scene.height_scanner = None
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
          kind=kind, tread=float(tread), proportion=1.0)},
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
    cfg.scene.height_scanner = None
  elif gui:
    # Classic flat ground plane: grid plane with a light gray base color.
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
      diffuse_color=(0.75, 0.75, 0.75), roughness=0.6)
  return cfg


def main():
  interactive = bool(args_cli.interactive)
  if interactive or args_cli.video:
    args_cli.num_envs = 1
  tread = resolve_tread(args_cli.checkpoint, args_cli.tread)
  kind, level = args_cli.terrain_kind, int(args_cli.terrain_level)
  print(f"[INFO] checkpoint={args_cli.checkpoint} task={args_cli.task} "
        f"terrain={kind} L{level} tread={tread} num_envs={args_cli.num_envs} "
        f"cmd=({args_cli.vx},{args_cli.vy},{args_cli.yaw}) "
        f"spawn_rand={args_cli.spawn_rand} interactive={interactive}", flush=True)

  env_cfg = build_env_cfg(args_cli, tread)
  reset_course_counter()
  env = gym.make(args_cli.task, cfg=env_cfg)
  base = env.unwrapped
  device = base.device

  robot = base.scene["robot"]
  joint_names = list(robot.data.joint_names)
  leg_indices = leg_joint_indices(joint_names)
  print(f"[INFO] robot joints={joint_names}", flush=True)
  print(f"[INFO] default leg joint pos="
        f"{robot.data.default_joint_pos[0, leg_indices].detach().cpu().numpy().round(3).tolist()}",
        flush=True)
  print(f"[INFO] robot root mass sum="
        f"{float(robot.root_physx_view.get_masses().sum()):.2f} kg", flush=True)

  actor = load_actor(args_cli.checkpoint, device=device)
  history = D1History(base.num_envs, device)

  torch.manual_seed(args_cli.seed)
  np.random.seed(args_cli.seed)
  obs, _ = env.reset()
  history.reset()

  num_envs = base.num_envs
  cmd_buf = torch.tensor(
    [[args_cli.vx, args_cli.vy, args_cli.yaw]],
    dtype=torch.float32, device=device).repeat(num_envs, 1)

  def policy_obs():
    command = cmd_buf
    pieces = robot_pieces(robot, leg_indices, command)
    return history.observe(*pieces)

  cmd_term = base.command_manager.get_term("base_velocity")

  def sync_cmd_to_manager():
    cmd_term.vel_command_b.copy_(cmd_buf)

  dt = base.step_dt
  if args_cli.seconds and args_cli.seconds > 0:
    max_steps = int(round(args_cli.seconds / dt))
  else:
    max_steps = 10**9

  outcomes = [None] * num_envs
  outcome_step = [None] * num_envs
  outcome_x = [None] * num_envs
  vel_samples = []
  tilt_limit = 1.2217304763960306    # 70 deg, same as MuJoCo/mjlab
  started = time.monotonic()
  obs_policy = policy_obs()

  cur_kind, cur_level = kind, level
  paused = False
  follow = bool(args_cli.follow_cam)
  cam = {"yaw": 0.0, "elev": 30.0, "dist": 3.2}
  last_ctrl_seq = 0
  last_reset_id = 0
  done_wall = None
  last_status_t = 0.0
  cur_iter = [0]
  env_ids1 = torch.tensor([0], dtype=torch.long, device=device)
  default_joint_pos = robot.data.default_joint_pos.clone()
  CTRL_PATH = Path("/tmp/isaac_d1_control.json")
  STATUS_PATH = Path("/tmp/isaac_d1_status.json")

  def follow_camera():
    p = robot.data.root_pos_w[0].detach().cpu().numpy()
    q = robot.data.root_quat_w[0].detach().cpu().numpy()
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]),
                     1 - 2 * (q[2] ** 2 + q[3] ** 2))
    yaw += math.radians(cam["yaw"])
    elev = math.radians(cam["elev"])
    d = float(cam["dist"])
    eye = (float(p[0] - d * math.cos(elev) * math.cos(yaw)),
           float(p[1] - d * math.cos(elev) * math.sin(yaw)),
           float(p[2] + d * math.sin(elev)))
    target = (float(p[0]), float(p[1]), float(p[2] + 0.1))
    base.sim.set_camera_view(eye, target)

  def teleport(new_kind, new_level):
    nonlocal obs_policy, done_wall, cur_kind, cur_level
    cur_kind, cur_level = new_kind, int(new_level)
    origin = base.scene.terrain.terrain_origins[cur_level, KINDS.index(cur_kind)].clone()
    base.scene.env_origins[0] = origin
    z = float(d1_spawn_height(cur_kind, cur_level))
    root_pos = origin + torch.tensor([0.0, 0.0, z], device=device, dtype=origin.dtype)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=origin.dtype)
    robot.write_root_pose_to_sim(
      torch.cat((root_pos.unsqueeze(0), quat), dim=-1), env_ids=env_ids1)
    robot.write_root_velocity_to_sim(
      torch.zeros((1, 6), device=device, dtype=origin.dtype), env_ids=env_ids1)
    robot.write_joint_state_to_sim(
      default_joint_pos[env_ids1], torch.zeros_like(default_joint_pos[env_ids1]),
      env_ids=env_ids1)
    robot.update(0.0)
    history.reset()
    for e in range(num_envs):
      outcomes[e] = None
      outcome_step[e] = None
      outcome_x[e] = None
    done_wall = None
    obs_policy = policy_obs()

  def write_status():
    if not interactive:
      return
    off = (robot.data.root_pos_w[0] - base.scene.env_origins[0]).detach().cpu().numpy()
    lin = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
    ang = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
    st = {
      "kind": cur_kind, "level": int(cur_level),
      "cmd": [round(float(v), 3) for v in cmd_buf[0].detach().cpu().numpy()],
      "actual": [round(float(lin[0]), 3), round(float(lin[1]), 3),
                 round(float(ang[2]), 3)],
      "paused": bool(paused), "follow": bool(follow),
      "cam": [float(cam["yaw"]), float(cam["elev"]), float(cam["dist"])],
      "result": outcomes[0], "x": round(float(off[0]), 2),
      "y": round(float(off[1]), 2), "z": round(float(off[2]), 2),
      "t": round(float(cur_iter[0]) * dt, 2), "step": int(cur_iter[0]),
    }
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False))
    os.replace(tmp, STATUS_PATH)

  def poll_control():
    nonlocal last_ctrl_seq, last_reset_id, paused, follow, cam
    try:
      data = json.loads(CTRL_PATH.read_text())
    except Exception:
      return None
    seq = int(data.get("seq", 0))
    if seq == last_ctrl_seq:
      return None
    last_ctrl_seq = seq
    cmd = data.get("cmd")
    if cmd is not None:
      cmd_buf[0] = torch.tensor([float(c) for c in cmd[:3]],
                                dtype=torch.float32, device=device)
      sync_cmd_to_manager()
    camv = data.get("cam")
    if camv is not None:
      cam = {"yaw": float(camv[0]), "elev": float(camv[1]), "dist": float(camv[2])}
    follow = bool(data.get("follow", follow))
    paused = bool(data.get("paused", paused))
    kind_req = data.get("kind", cur_kind)
    level_req = int(data.get("level", cur_level))
    reset_id = int(data.get("reset", 0))
    need_reset = (kind_req != cur_kind or level_req != cur_level
                  or reset_id != last_reset_id)
    last_reset_id = reset_id
    if need_reset:
      teleport(kind_req, level_req)
    if data.get("quit"):
      return "quit"
    return "ok"

  sync_cmd_to_manager()
  if interactive:
    CTRL_PATH.unlink(missing_ok=True)
    teleport(cur_kind, cur_level)
    write_status()
    if follow:
      follow_camera()
  if args_cli.trace:
    print(f"[TRACE] first obs shape={tuple(obs_policy.shape)} "
          f"absmax={float(obs_policy.abs().max()):.3f}", flush=True)

  cam_sensor = None
  ffmpeg_proc = None
  if args_cli.video:
    if not getattr(args_cli, "enable_cameras", False):
      raise RuntimeError("--video requires --enable_cameras (with --headless)")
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
    elev = math.radians(20.0)
    d = 3.0
    eye = (float(p[0] - d * math.cos(elev) * math.cos(yaw)),
           float(p[1] - d * math.cos(elev) * math.sin(yaw)),
           float(p[2] + d * math.sin(elev)))
    target = (float(p[0]), float(p[1]), float(p[2] + 0.1))
    cam_sensor.set_world_poses_from_view(
      torch.tensor([eye], device=device, dtype=torch.float32),
      torch.tensor([target], device=device, dtype=torch.float32))

  video_frames = 0
  step = 0
  with torch.inference_mode():
    if args_cli.dump_obs:
      o0 = policy_obs()[0].detach().cpu().numpy()
      print(f"[DUMP] initial obs={o0.round(4).tolist()}", flush=True)
      a0 = actor(policy_obs())[0].detach().cpu().numpy()
      print(f"[DUMP] step0 action={a0.round(4).tolist()}", flush=True)
    while step < max_steps:
      cur_iter[0] = step
      if interactive:
        if not simulation_app.is_running():
          break
        ev = poll_control()
        if ev == "quit":
          break
        if paused:
          simulation_app.update()
          if follow:
            follow_camera()
          now = time.monotonic()
          if now - last_status_t > 0.1:
            write_status()
            last_status_t = now
          time.sleep(0.02)
          continue
      action = actor(obs_policy)
      if not torch.isfinite(action).all():
        raise RuntimeError("Non-finite policy action")
      if args_cli.dump_obs and step == 0:
        print(f"[DUMP] first action={action[0].detach().cpu().numpy().round(4).tolist()}", flush=True)
      history.set_action(action)
      if cam_sensor is not None:
        set_video_camera()
      step_out = env.step(action)
      step += 1
      if cam_sensor is not None:
        cam_sensor.update(dt=float(dt))
        frame = cam_sensor.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
        ffmpeg_proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        video_frames += 1
      if args_cli.dump_obs and step - 1 in (0, 1, 25, 100):
        am = base.action_manager
        print(f"[DUMP] i={step - 1} cmd={base.command_manager.get_command('base_velocity')[0].tolist()} "
              f"processed={am.get_term('joint_pos').processed_actions[0].tolist()} "
              f"wheel_tgt={am.get_term('wheel_vel').processed_actions[0].tolist()} "
              f"wheel_vel={robot.data.joint_vel[0, 12:].tolist()} "
              f"joint_pos={robot.data.joint_pos[0, leg_indices].tolist()}", flush=True)
      # step_out = (obs, reward, terminated, truncated, extras)
      off = robot.data.root_pos_w - base.scene.env_origins
      lin = robot.data.root_lin_vel_b
      ang = robot.data.root_ang_vel_b
      gz = robot.data.projected_gravity_b[:, 2]
      if args_cli.trace and ((step - 1) % 25 == 0 or step == max_steps):
        print(f"[TRACE] i={step - 1:4d} t={(step - 1) * dt:5.2f}s "
              f"off=({float(off[0,0]):+.2f},{float(off[0,1]):+.2f}) "
              f"z={float(off[0,2]):+.2f} lin=({float(lin[0,0]):+.2f},{float(lin[0,1]):+.2f}) "
              f"wz={float(ang[0,2]):+.2f}", flush=True)
      if not interactive and kind in ("flat", "rough"):
        vel_samples.append(torch.stack((lin[:, 0], lin[:, 1], ang[:, 2]), -1).detach().cpu())
        if kind == "rough":
          tilt = torch.acos((-gz).clamp(-1.0, 1.0))
          for e in range(num_envs):
            if outcomes[e] is None and bool(tilt[e] > tilt_limit):
              outcomes[e] = "fall"
              outcome_step[e] = step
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
            outcome_step[e] = step
            outcome_x[e] = float(off[e, 0])
        if interactive:
          if outcomes[0] is not None:
            if done_wall is None:
              done_wall = time.monotonic()
            elif time.monotonic() - done_wall > 1.5:
              teleport(cur_kind, cur_level)
              write_status()
          else:
            done_wall = None
        elif all(o is not None for o in outcomes):
          break
      if follow:
        follow_camera()
      obs_policy = policy_obs()
      if interactive:
        now = time.monotonic()
        if now - last_status_t > 0.1:
          write_status()
          last_status_t = now
      elif args_cli.loop and not simulation_app.is_running():
        break

  off = (robot.data.root_pos_w - base.scene.env_origins).detach().cpu().numpy()
  summary = {
    "engine": "isaaclab", "terrain": cur_kind if interactive else kind,
    "level": int(cur_level if interactive else level), "tread": tread,
    "num_envs": num_envs, "seconds": args_cli.seconds,
    "cmd": [round(float(v), 3) for v in cmd_buf[0].detach().cpu().numpy()],
    "steps": step, "wall_s": round(time.monotonic() - started, 2),
  }
  if kind in ("flat", "rough") and not interactive:
    arr = torch.cat(vel_samples, 0).numpy()
    skip_rows = 100 * num_envs            # skip 2 s like the mjlab 3-axis eval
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
  # simulation_app.close() can hang in render() under headless; stdout is flushed.
  sys.stdout.flush()
  os._exit(rc)
