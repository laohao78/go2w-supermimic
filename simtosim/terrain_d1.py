"""D1 v7 terrain courses in robot-relative MuJoCo coordinates (spawn at x=y=0).

Exact port of ``go2w_supermimic/env/terrain.py`` CourseCfg.function with
``bidirectional=True`` and the v7 layout ``gen.size = (16, 16)``: the source
half is 8 x 16 m, mirrored about the spawn plane (x=8 in training) and
translated so the robot spawns at the origin facing +x.
"""
from __future__ import annotations

import math
import numpy as np

STEP_HEIGHTS = (0.02, 0.04, 0.08, 0.12, 0.16, 0.20)
KINDS = ("flat", "up", "down", "platform", "slope", "rubble")

COURSE_EXIT_X = 5.4
LATERAL_LIMIT_Y = 2.7
BACK_LIMIT_X = -0.65
GROUND_HALF_X = 7.0
GROUND_HALF_Y = 8.0
SPAWN_HEIGHT = 0.46


def spawn_height(kind: str, level: int = 0) -> float:
  """Base height at reset: down courses spawn on top of the 5-step staircase."""
  if kind == "down":
    return SPAWN_HEIGHT + 5 * STEP_HEIGHTS[int(level)]
  return SPAWN_HEIGHT


def course_boxes(kind: str, level: int = 0, tread: float = 0.30, seed: int = 0, rng=None):
  """Return course boxes (full sizes) relative to the spawn point.

  Each box is ``{"pos": (x, y, z), "size": (a, b, c), "quat": (w, x, y, z)}``
  where sizes are full lengths. The ground plane itself is added by the caller.
  ``rng`` optionally supplies a shared Generator (to mirror mjlab's terrain
  generator stream for identical rubble layouts).
  """
  if kind not in KINDS:
    raise ValueError(f"Unknown terrain kind: {kind!r}")
  level = int(level)
  if not 0 <= level <= 5:
    raise ValueError("Terrain level must be 0..5")
  if kind == "flat":
    return []
  h = STEP_HEIGHTS[level]
  difficulty = level / 5.0
  # v7 sets gen.size = (16, 16); bidirectional trims the source half to sx=8
  # while sy stays 16 (the lane is 16 m wide, spawn at y = sy/2).
  sx, sy = 8.0, 16.0
  boxes = []

  def box(x, y, z, a, b, c, yaw=0.0, pitch=0.0):
    # Trim the source half at its spawn plane before mirroring.
    if yaw == 0.0 and pitch == 0.0:
      left, right = max(1.0, x - a / 2), x + a / 2
      if right <= left:
        return
      x, a = (left + right) / 2, right - left
    cy, ss = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    placements = [
      (x + 7.0, (cy * cp, -ss * sp, cy * sp, ss * cp)),
      (9.0 - x, (cy * cp, -ss * sp, -cy * sp, -ss * cp)),
    ]
    for xx, quat in placements:
      boxes.append({"pos": (xx - 8.0, y - sy / 2, z),
                    "size": (a, b, c), "quat": quat})

  if kind in ("up", "down"):
    n = 5
    if kind == "up":
      for k in range(n):
        start = 2.0 + k * tread
        box((start + sx) / 2, sy / 2, (k + 1) * h / 2, sx - start, sy, (k + 1) * h)
    else:
      for k in range(n):
        end = 2.0 + k * tread
        height = (n - k) * h
        box(end / 2, sy / 2, height / 2, end, sy, height)
  elif kind == "platform":
    for x in (2.6, 4.6):
      box(x, sy / 2, h / 2, 0.9, sy, h)
  elif kind == "slope":
    angle = math.radians(3 + (15 - 3) * difficulty)
    length = 3.0
    thickness = 0.16
    center_z = length / 2 * math.sin(angle) - thickness / 2 * math.cos(angle)
    box(3.5, sy / 2, center_z, length, sy, thickness, pitch=-angle)
    end = 3.5 + length / 2 * math.cos(angle)
    top = length * math.sin(angle)
    box((end + sx) / 2, sy / 2, top / 2, sx - end, sy, top)
  elif kind == "rubble":
    rng = rng if rng is not None else np.random.default_rng(seed)
    for x in np.arange(2.15, 5.9, 0.48):
      for y in np.arange(0.35, sy - 0.2, 0.52):
        a, b = rng.uniform(0.35, 0.65, 2)
        height = h * rng.uniform(0.35, 0.7)
        xx, yy = x + rng.uniform(-0.12, 0.12), y + rng.uniform(-0.12, 0.12)
        yaw = rng.uniform(-math.pi, math.pi)
        box(xx, yy, height / 2, a, b, height, yaw=yaw)
        rng.uniform(0.3, 0.55)  # shade draw in CourseCfg.function (keeps rng stream)
        if rng.random() < 0.25 + 0.35 * difficulty:
          cap = h - height
          pitch = rng.uniform(-0.15, 0.15) * difficulty
          half_z = (cap * math.cos(pitch) + a * 0.65 * abs(math.sin(pitch))) / 2
          box(xx + 0.04, yy - 0.03, h - half_z, a * 0.65, b * 0.65, cap,
              yaw=yaw + 0.6, pitch=pitch)
  return boxes


def mjlab_rubble_boxes(level: int = 5, seed: int = 0, num_rows: int = 4, row: int = 0,
                       tread: float = 0.30, difficulty_range=(1.0, 1.0)):
  """Replicate mjlab's random-terrain rng stream (num_cols=1, one sub-terrain).

  For each grid cell mjlab draws ``choice(1, p=[1])`` and ``uniform(lower, upper)``
  before calling the sub-terrain function, all from the same Generator.
  """
  rng = np.random.default_rng(seed)
  proportions = np.array([1.0])
  proportions /= proportions.sum()
  boxes = []
  for _ in range(row + 1):
    rng.choice(1, p=proportions)
    rng.uniform(*difficulty_range)
    boxes = course_boxes("rubble", level, tread=tread, rng=rng)
  return boxes


PATCH_SPACING = 24.0


def all_course_boxes(tread: float = 0.30, seed: int = 0):
  """All (kind, level) courses laid out on a grid, for instant scene switching.

  Patch (kind_index, level) is centred at (kind_index*24, level*24).
  """
  boxes = []
  for ki, kind in enumerate(KINDS):
    for level in range(6):
      ox, oy = ki * PATCH_SPACING, level * PATCH_SPACING
      for b in course_boxes(kind, level, tread=tread, seed=seed):
        x, y, z = b["pos"]
        boxes.append({"pos": (x + ox, y + oy, z), "size": b["size"], "quat": b["quat"]})
  return boxes
