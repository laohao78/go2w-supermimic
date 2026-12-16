"""D1 observation / action contract shared by the native MuJoCo sim-to-sim and deployment.

Single frame (49):
  [base_ang_vel 3 (body frame)]
  [projected_gravity 3 (body frame)]
  [joint_pos - default_pose 12]
  [joint_vel * 0.05 12]
  [last_action 16]
  [command 3 (vx, vy, yaw, body frame)]

History: 5 frames, term-major (each term's 5 frames contiguous, oldest first),
filled with the first frame on reset -> 245 dims.
"""
from __future__ import annotations

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in LEGS
                        for joint in ("hip", "thigh", "calf"))
WHEEL_JOINT_NAMES = tuple(f"{leg}_foot_joint" for leg in LEGS)

DEFAULT_LEG_POSE = np.array([0.0, 0.8, -1.5] * 4, dtype=np.float64)
LEG_ACTION_SCALE = np.array([0.25, 0.6, 0.8] * 4, dtype=np.float64)
WHEEL_ACTION_SCALE = 35.0
WHEEL_ACTION_CLIP = 50.0

HISTORY = 5
TERM_WIDTHS = (3, 3, 12, 12, 16, 3)
FRAME_DIM = sum(TERM_WIDTHS)       # 49
OBS_DIM = FRAME_DIM * HISTORY      # 245
ACTION_DIM = 16

PHYSICS_DT = 0.005
CONTROL_DT = 0.02
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)   # 4
SPAWN_HEIGHT = 0.46


class D1Observation:
  """Builds the 245-D actor observation with the training frame order/scaling."""

  def __init__(self, history: int = HISTORY):
    if history != HISTORY:
      raise ValueError(f"D1 checkpoint expects history={HISTORY}")
    self.history = history
    self.histories = [np.zeros((history, w), np.float32) for w in TERM_WIDTHS]
    self.last_action = np.zeros(ACTION_DIM, np.float32)
    self.first = True

  def reset(self):
    for hist in self.histories:
      hist.fill(0.0)
    self.last_action.fill(0.0)
    self.first = True

  def observe(self, ang_vel, gravity, joint_pos_rel, joint_vel, command) -> np.ndarray:
    """Refresh the history with the current state + previous action and flatten."""
    pieces = (ang_vel, gravity, joint_pos_rel, np.asarray(joint_vel) * 0.05,
              self.last_action, command)
    for hist, value in zip(self.histories, pieces):
      value = np.asarray(value, dtype=np.float32)
      if self.first:
        hist[:] = value
      else:
        hist[:-1] = hist[1:]
        hist[-1] = value
    self.first = False
    return np.concatenate([hist.reshape(-1) for hist in self.histories]).astype(np.float32)

  def set_action(self, action):
    self.last_action[:] = np.asarray(action, dtype=np.float32)


def leg_targets(action, default=DEFAULT_LEG_POSE) -> np.ndarray:
  action = np.asarray(action, dtype=np.float64)
  return default + LEG_ACTION_SCALE * action[:12]


def wheel_targets(action) -> np.ndarray:
  action = np.asarray(action, dtype=np.float64)
  return np.clip(action[12:] * WHEEL_ACTION_SCALE, -WHEEL_ACTION_CLIP, WHEEL_ACTION_CLIP)
