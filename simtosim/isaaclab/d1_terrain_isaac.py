"""D1 v7 course sub-terrain for Isaac Lab (exact box geometry from terrain_d1.py).

Isaac Lab sub-terrains must extend over [0, size_x] x [0, size_y]; the robot
spawn origin is returned as (size_x/2, size_y/2, 0) = the course spawn point.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh
from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
  sys.path.insert(0, str(HERE.parent))
from terrain_d1 import KINDS, course_boxes, mjlab_rubble_boxes  # noqa: E402

# The terrain generator calls the sub-terrain function once per cell in order.
# Rubble layouts cycle over mjlab's 4 generator rows (num_rows=4, seed=cfg.seed).
_COURSE_CELL = {"n": 0}


def reset_course_counter():
  _COURSE_CELL["n"] = 0

# Outward-facing triangles of a unit cube (vertices: bits xyz, see _append_box).
_CUBE_FACES = np.array([
  [0, 3, 2], [0, 2, 1],   # z-
  [4, 5, 6], [4, 6, 7],   # z+
  [0, 1, 5], [0, 5, 4],   # y-
  [3, 7, 6], [3, 6, 2],   # y+
  [0, 4, 7], [0, 7, 3],   # x-
  [1, 2, 6], [1, 6, 5],   # x+
], dtype=np.int64)
_CUBE_CORNERS = np.array([
  [-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
  [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5],
], dtype=np.float64)


def _quat_to_matrix(q):
  w, x, y, z = (float(v) for v in q)
  return np.array([
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ], dtype=np.float64)


def _append_box(vertices, faces, center, size, quat=(1., 0., 0., 0.)):
  corners = _CUBE_CORNERS * np.asarray(size, dtype=np.float64)
  corners = corners @ _quat_to_matrix(quat).T + np.asarray(center, dtype=np.float64)
  base = len(vertices)
  vertices.extend(corners.tolist())
  faces.extend((_CUBE_FACES + base).tolist())


def _axis_aligned_union_surface(boxes):
  """Occupy a coordinate grid and emit only the outer boundary faces of the union.

  Avoids overlapping/coplanar internal triangles in PhysX triangle-mesh collision
  for axis-aligned courses (up/down/platform).
  """
  eps = 1e-9
  bounds = []
  for b in boxes:
    cx, cy, cz = b["pos"]
    a, bb, c = b["size"]
    bounds.append((cx - a / 2, cx + a / 2, cy - bb / 2, cy + bb / 2,
                   cz - c / 2, cz + c / 2))
  xs = sorted({round(v, 7) for q in bounds for v in (q[0], q[1])})
  ys = sorted({round(v, 7) for q in bounds for v in (q[2], q[3])})
  zs = sorted({round(v, 7) for q in bounds for v in (q[4], q[5])})
  nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
  occ = np.zeros((nx, ny, nz), dtype=bool)
  for i in range(nx):
    xm = (xs[i] + xs[i + 1]) * 0.5
    for j in range(ny):
      ym = (ys[j] + ys[j + 1]) * 0.5
      for k in range(nz):
        zm = (zs[k] + zs[k + 1]) * 0.5
        for x0, x1, y0, y1, z0, z1 in bounds:
          if x0 + eps < xm < x1 - eps and y0 + eps < ym < y1 - eps and z0 + eps < zm < z1 - eps:
            occ[i, j, k] = True
            break
  vertices, faces = [], []

  def is_occ(i, j, k):
    return 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and occ[i, j, k]

  def quad(p):
    base = len(vertices)
    vertices.extend([list(c) for c in p])
    faces.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])

  for i in range(nx):
    x0, x1 = xs[i], xs[i + 1]
    for j in range(ny):
      y0, y1 = ys[j], ys[j + 1]
      for k in range(nz):
        if not occ[i, j, k]:
          continue
        z0, z1 = zs[k], zs[k + 1]
        if not is_occ(i + 1, j, k):
          quad([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)])
        if not is_occ(i - 1, j, k):
          quad([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)])
        if not is_occ(i, j + 1, k):
          quad([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)])
        if not is_occ(i, j - 1, k):
          quad([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)])
        if not is_occ(i, j, k + 1):
          quad([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])
        if not is_occ(i, j, k - 1):
          quad([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)])
  return vertices, faces


def d1_course_function(difficulty, cfg):
  """Isaac Lab SubTerrainBaseCfg function: returns ([trimesh], origin).

  ``cfg.kind == "all"`` builds a 6x6 grid (rows = level 0..5, cols = KINDS)
  for the interactive viewer, selected by the per-cell call counter.
  """
  seed = int(getattr(cfg, "seed", 0) or 0)
  cell = _COURSE_CELL["n"]
  _COURSE_CELL["n"] += 1
  if cfg.kind == "all":
    kind = KINDS[cell % 6]
    level = int(cell // 6) % 6
  else:
    kind = cfg.kind
    level = int(round(float(difficulty) * 5))
    level = max(0, min(5, level))
  sx, sy = float(cfg.size[0]), float(cfg.size[1])
  ox, oy = sx / 2.0, sy / 2.0
  vertices, faces = [], []
  # Base slab with its top at z = 0 (matches the MuJoCo ground plane).
  _append_box(vertices, faces, (ox, oy, -0.1), (sx, sy, 0.2))
  if kind == "rubble":
    if cfg.kind == "all":
      boxes = course_boxes("rubble", level, tread=float(cfg.tread), seed=seed + level)
    else:
      boxes = mjlab_rubble_boxes(level, seed=seed, num_rows=4, row=cell % 4)
  else:
    boxes = course_boxes(kind, level, tread=float(cfg.tread), seed=seed)
  shifted = []
  for box in boxes:
    x, y, z = box["pos"]
    shifted.append({"pos": (x + ox, y + oy, z), "size": box["size"],
                    "quat": box["quat"]})
  axis_aligned = kind in ("flat", "up", "down", "platform")
  if axis_aligned:
    slab = {"pos": (ox, oy, -0.1), "size": (sx, sy, 0.2), "quat": (1., 0., 0., 0.)}
    verts, faces = _axis_aligned_union_surface([slab] + shifted)
    vertices = [tuple(v) for v in verts]
  else:
    for box in shifted:
      x, y, z = box["pos"]
      _append_box(vertices, faces, (x, y, z), box["size"], box["quat"])
  mesh = trimesh.Trimesh(vertices=np.asarray(vertices, dtype=np.float64),
                         faces=np.asarray(faces, dtype=np.int64), process=False)
  origin = np.array([ox, oy, 0.0], dtype=np.float64)
  return [mesh], origin


@configclass
class D1CourseSubTerrainCfg(SubTerrainBaseCfg):
  function: callable = d1_course_function
  kind: str = "up"
  tread: float = 0.30
