"""Robot description shared by the environment, bridge and learner.

Only names, gains and action scales are stored here; the heavy mjlab imports
stay inside the per-robot config modules and are loaded on demand.
"""

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RobotSpec:
  name: str
  legs: tuple[str, ...]
  leg_joint_names: tuple[str, ...]
  wheel_joint_names: tuple[str, ...]
  wheel_geom_names: tuple[str, ...]
  wheel_link_names: tuple[str, ...]
  base_body: str
  com_body: str
  robot_cfg_fn: Callable[[], Any]
  # Per-leg-joint vectors in FL/FR/RL/RR hip-thigh-calf order.
  leg_kp: tuple[float, ...]
  leg_kd: tuple[float, ...]
  leg_effort: tuple[float, ...]
  wheel_kd: float
  wheel_effort: float
  leg_action_scale: float
  wheel_action_scale: float
  wheel_action_clip: float
  policy_format: str


def get_robot_spec(name: str = "go2w") -> RobotSpec:
  if name == "go2w":
    from .config import (
      LEG_JOINT_NAMES, LEGS, WHEEL_GEOM_NAMES, WHEEL_JOINT_NAMES,
      get_go2w_robot_cfg,
    )
    return RobotSpec(
      name="go2w", legs=LEGS,
      leg_joint_names=LEG_JOINT_NAMES, wheel_joint_names=WHEEL_JOINT_NAMES,
      wheel_geom_names=WHEEL_GEOM_NAMES,
      wheel_link_names=tuple(f"{leg}_wheel_link" for leg in LEGS),
      base_body="base_link", com_body="base_link",
      robot_cfg_fn=get_go2w_robot_cfg,
      leg_kp=(20.0, 20.0, 40.0) * 4,
      leg_kd=(1.0, 1.0, 2.0) * 4,
      leg_effort=(23.5, 23.5, 45.0) * 4,
      wheel_kd=2.0, wheel_effort=45.0,
      leg_action_scale=0.25, wheel_action_scale=15.0, wheel_action_clip=35.0,
      policy_format="go2w-flat-policy-v1",
    )
  if name == "d1":
    from .d1.config import (
      LEG_ACTION_SCALE, LEG_DAMPING, LEG_EFFORT_LIMIT, LEG_JOINT_NAMES, LEGS,
      LEG_STIFFNESS, WHEEL_ACTION_CLIP, WHEEL_ACTION_SCALE, WHEEL_EFFORT_LIMIT,
      WHEEL_GEOM_NAMES, WHEEL_JOINT_NAMES, WHEEL_LINK_NAMES, WHEEL_DAMPING,
      get_d1_robot_cfg,
    )
    return RobotSpec(
      name="d1", legs=LEGS,
      leg_joint_names=LEG_JOINT_NAMES, wheel_joint_names=WHEEL_JOINT_NAMES,
      wheel_geom_names=WHEEL_GEOM_NAMES, wheel_link_names=WHEEL_LINK_NAMES,
      # base_link is a massless dummy root; the front trunk carries 9.2 kg and
      # is the body that COM randomisation/context can actually move.
      base_body="base_link", com_body="F_base_link",
      robot_cfg_fn=get_d1_robot_cfg,
      leg_kp=(LEG_STIFFNESS,) * 12,
      leg_kd=(LEG_DAMPING,) * 12,
      leg_effort=(LEG_EFFORT_LIMIT,) * 12,
      wheel_kd=WHEEL_DAMPING, wheel_effort=WHEEL_EFFORT_LIMIT,
      leg_action_scale=LEG_ACTION_SCALE,
      wheel_action_scale=WHEEL_ACTION_SCALE,
      wheel_action_clip=WHEEL_ACTION_CLIP,
      policy_format="d1-flat-policy-v1",
    )
  raise ValueError(f"Unknown robot: {name!r} (expected 'go2w' or 'd1')")


ROBOT_NAMES = ("go2w", "d1")
