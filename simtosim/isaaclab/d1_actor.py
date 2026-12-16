"""Standalone copy of the D1 SuperMimic actor (pure PyTorch, no mjlab dependency).

Matches go2w_supermimic/core/policy.py Actor + world_model.py RunningNorm so the
training checkpoint's ``actor`` state_dict can be loaded directly inside the
Isaac Sim Python environment.
"""
from __future__ import annotations

import torch
from torch import nn

FRAME_DIM = 49
LEGACY_FRAME_DIM = 53


class RunningNorm(nn.Module):
  def __init__(self, dim):
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(1e-4))

  @property
  def scale(self):
    return self.var.clamp_min(1e-6).sqrt()

  def forward(self, x):
    return ((x - self.mean) / self.scale).clamp(-10, 10)


class Network(nn.Module):
  def __init__(self, inputs, outputs, hidden):
    super().__init__()
    self.norm = RunningNorm(inputs)
    layers = []
    for n in hidden:
      layers.extend((nn.Linear(inputs, n), nn.ELU()))
      inputs = n
    layers.append(nn.Linear(inputs, outputs))
    self.net = nn.Sequential(*layers)

  def forward(self, x):
    return self.net(self.norm(x))


class Actor(Network):
  def __init__(self, history=5, hidden=(256, 128, 64), actor_wheel_vel=False):
    super().__init__((LEGACY_FRAME_DIM if actor_wheel_vel else FRAME_DIM) * history,
                     16, hidden)
    self.actor_wheel_vel = actor_wheel_vel
    self.history, self.hidden = history, tuple(hidden)

  def forward(self, obs):
    return super().forward(obs).tanh()


def load_actor(path, device="cuda"):
  ckpt = torch.load(path, map_location="cpu", weights_only=True)
  fmt = ckpt.get("format") or ""
  if not fmt.endswith("-terrain-policy-v1") and not fmt.endswith("-flat-policy-v1"):
    raise ValueError(f"Unsupported checkpoint format: {fmt!r}")
  if ckpt.get("actor_wheel_vel", False):
    raise ValueError("Legacy 53-dim actor is not supported")
  actor = Actor(ckpt["history"], ckpt["actor_hidden"], False)
  actor.load_state_dict(ckpt["actor"])
  return actor.to(device).eval()
