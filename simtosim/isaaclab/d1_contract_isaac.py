"""D1 actor observation contract for Isaac Lab (batched torch tensors).

Single frame 49 = [base_ang_vel(3) | projected_gravity(3) | joint_pos-default(12)
                   | joint_vel*0.05(12) | last_action(16) | command(3)]
History 5 frames per term, oldest first, each frame contiguous (matches
push_history / contract_d1.D1Observation), first frame fills history -> 245.
"""
from __future__ import annotations

import torch

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in LEGS
                        for joint in ("hip", "thigh", "calf"))
WHEEL_JOINT_NAMES = tuple(f"{leg}_foot_joint" for leg in LEGS)

HISTORY = 5
TERM_WIDTHS = (3, 3, 12, 12, 16, 3)
FRAME_DIM = 49
ACTION_DIM = 16


class D1History:
  """Batched 5-frame term-major history, filled with the first frame on reset."""

  def __init__(self, num_envs: int, device):
    self.num_envs = int(num_envs)
    self.device = device
    self.histories = [torch.zeros(self.num_envs, HISTORY, w, device=device)
                      for w in TERM_WIDTHS]
    self.last_action = torch.zeros(self.num_envs, ACTION_DIM, device=device)
    self.first = torch.ones(self.num_envs, dtype=torch.bool, device=device)

  def reset(self):
    for hist in self.histories:
      hist.zero_()
    self.last_action.zero_()
    self.first.fill_(True)

  def observe(self, ang_vel, gravity, joint_pos_rel, joint_vel, command):
    pieces = (ang_vel, gravity, joint_pos_rel, joint_vel * 0.05,
              self.last_action, command)
    for i, (hist, value) in enumerate(zip(self.histories, pieces)):
      value = value.to(self.device, dtype=torch.float32)
      v = value.unsqueeze(1)                         # [N, 1, width]
      shifted = torch.cat((hist[:, 1:, :], v), dim=1)
      if self.first.any():
        shifted[self.first] = v[self.first].expand(-1, HISTORY, hist.shape[2])
      self.histories[i] = shifted
    self.first.fill_(False)
    return torch.cat([h.reshape(self.num_envs, -1) for h in self.histories], dim=-1)

  def set_action(self, action):
    self.last_action.copy_(action.detach().to(self.device, dtype=torch.float32))


def leg_joint_indices(joint_names):
  """Indices of the 12 canonical leg joints in Isaac Lab's joint ordering."""
  names = list(joint_names)
  return [names.index(n) for n in LEG_JOINT_NAMES]


def robot_pieces(robot, leg_indices, command):
  """Extract the 5 non-action frame terms from an Isaac Lab articulation."""
  data = robot.data
  ang_vel = data.root_ang_vel_b
  gravity = data.projected_gravity_b
  joint_pos_rel = (data.joint_pos[:, leg_indices]
                   - data.default_joint_pos[:, leg_indices])
  joint_vel = data.joint_vel[:, leg_indices]
  return ang_vel, gravity, joint_pos_rel, joint_vel, command
