"""D1 wheel-legged robot asset adapter for mjlab.

Twelve position-controlled leg joints and four velocity-controlled wheels.
The MJCF comes from ``DDT_Lab/ddt_ros2_control/urdfs/d1_description/mujoco``;
its meshes are shared with ``d1h_description`` and copied next to this file.

The source XML ships sixteen torque ``<motor>`` actuators. Those are removed in
``get_spec`` because mjlab declares its own position/velocity actuators, and a
leftover motor on the same joint would double-actuate it.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

D1_XML = Path(__file__).parent / "model" / "robot.xml"

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in LEGS
                        for joint in ("hip", "thigh", "calf"))
WHEEL_JOINT_NAMES = tuple(f"{leg}_foot_joint" for leg in LEGS)
WHEEL_GEOM_NAMES = tuple(f"{leg}_foot_collision" for leg in LEGS)
WHEEL_LINK_NAMES = tuple(f"{leg}_foot" for leg in LEGS)

# Real D1 drive configuration (DDT_Lab DDT_D1_CFG).
LEG_STIFFNESS = 60.0
LEG_DAMPING = 2.0
LEG_EFFORT_LIMIT = 60.0
LEG_ARMATURE = 0.0535
WHEEL_DAMPING = 0.5
WHEEL_EFFORT_LIMIT = 12.0

# mjlab policy action parameters. Wheel scale matches the D1 ROS controller
# (5.0); the clip is the 50 rad/s wheel velocity limit.
LEG_ACTION_SCALE = 0.25
WHEEL_ACTION_SCALE = 5.0
WHEEL_ACTION_CLIP = 50.0


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(D1_XML))
  spec.modelname = "d1"
  # Scene solver options are owned by the task, not the attached robot.
  spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  spec.option.impratio = 1.0
  # mjlab builds its own actuators from EntityCfg.
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  # Name every collision so domain randomisation can select actual contacts.
  for i, geom in enumerate(spec.geoms):
    if geom.contype or geom.conaffinity:
      # Warp MULTICCD cannot handle nonzero margins on these cylinder/box pairs.
      geom.margin = 0.0
      if not geom.name:
        geom.name = f"body_{i}_collision"
  return spec


def get_d1_robot_cfg() -> EntityCfg:
  """Return a fresh D1 entity config."""
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      # Wheel centres are 0.369 m below the base at the default pose and the
      # wheels are 0.087 m in radius, so 0.46 m just clears the ground.
      pos=(0.0, 0.0, 0.46),
      joint_pos={
        ".*L_hip_joint": 0.0, ".*R_hip_joint": 0.0,
        ".*_thigh_joint": 0.8, ".*_calf_joint": -1.5,
        ".*_foot_joint": 0.0,
      },
      joint_vel={".*": 0.0},
    ),
    collisions=(CollisionCfg(
      geom_names_expr=(".*_collision",), contype=1, conaffinity=1,
      condim={".*_foot_collision": 3, ".*": 1},
      priority={".*_foot_collision": 1, ".*": 0},
    ),),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinPositionActuatorCfg(
          target_names_expr=LEG_JOINT_NAMES,
          stiffness=LEG_STIFFNESS, damping=LEG_DAMPING,
          effort_limit=LEG_EFFORT_LIMIT, armature=LEG_ARMATURE,
        ),
        BuiltinVelocityActuatorCfg(
          target_names_expr=WHEEL_JOINT_NAMES,
          damping=WHEEL_DAMPING, effort_limit=WHEEL_EFFORT_LIMIT,
        ),
      ),
      soft_joint_pos_limit_factor=0.9,
    ),
  )
