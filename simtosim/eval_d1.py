"""L5 / 3-axis evaluation of the D1 ONNX policy in native MuJoCo (no mjlab).

Terrain cases use spawn perturbations matching the training reset event
(x/y +-0.1 m, yaw +-0.08 rad). Rubble reproduces mjlab's 4 terrain layouts
(num_rows=4, seed 0) via ``mjlab_rubble_boxes`` with trials spread across rows.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from simtosim_d1 import D1Sim, DEFAULT_ONNX, run_episode  # noqa: E402
from terrain_d1 import mjlab_rubble_boxes  # noqa: E402

CASES = [
  ("flat", 0, (0.5, 0.2, 0.3), 10.0),
  ("up", 2, (0.4, 0.0, 0.0), 30.0),
  ("up", 3, (0.4, 0.0, 0.0), 30.0),
  ("up", 4, (0.4, 0.0, 0.0), 30.0),
  ("up", 5, (0.4, 0.0, 0.0), 30.0),
  ("up", 5, (0.3, 0.0, 0.0), 50.0),
  ("up", 5, (0.6, 0.0, 0.0), 30.0),
  ("down", 5, (0.4, 0.0, 0.0), 30.0),
  ("platform", 5, (0.4, 0.0, 0.0), 30.0),
  ("slope", 5, (0.4, 0.0, 0.0), 30.0),
  ("rubble", 5, (0.4, 0.0, 0.0), 60.0),
]


def _spawn(rng):
  x0, y0 = rng.uniform(-0.1, 0.1, 2)
  yaw0 = rng.uniform(-0.08, 0.08)
  return float(x0), float(y0), float(yaw0)


def _report(label, outcomes):
  res = [o["result"] for o in outcomes]
  n = len(res)
  succ = res.count("success"); lat = res.count("lateral"); back = res.count("back")
  fall = res.count("fall"); tout = res.count("timeout") + res.count("done")
  times = [o["time"] for o in outcomes if o["result"] == "success"]
  xs = [o["x"] for o in outcomes]
  print(f"{label:20s} {succ:3d}/{n:<3d} {lat:4d} {back:4d} {fall:4d} {tout:4d} "
        f"{np.mean(times) if times else float('nan'):6.1f} {np.mean(xs):6.2f}", flush=True)


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
  p.add_argument("--trials", type=int, default=8, help="Trials for non-rubble terrain cases")
  p.add_argument("--rubble-trials", type=int, default=32, help="Trials for rubble (4 rows)")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args(argv)
  print(f"onnx: {args.onnx}  trials: {args.trials}  rubble trials: {args.rubble_trials}", flush=True)
  print(f"{'case':20s} {'succ':>7s} {'lat':>4s} {'back':>4s} {'fall':>4s} {'tout':>4s} {'mean_t':>6s} {'mean_x':>6s}")
  for kind, level, cmd, seconds in CASES:
    label = f"{kind} L{level} @{cmd[0]}"
    if kind == "flat":
      sim = D1Sim(args.onnx, kind, level, cmd)
      s = run_episode(sim, seconds)
      print(f"{'flat 3axis':20s} actual {s['actual_vx']}/{s['actual_vy']}/{s['actual_wz']} "
            f"err {s['err_vx']}/{s['err_vy']}/{s['err_wz']}", flush=True)
      continue
    if kind == "rubble":
      rows = 4
      per_row = max(1, args.rubble_trials // rows)
      outcomes = []
      for row in range(rows):
        boxes = mjlab_rubble_boxes(level, seed=args.seed, num_rows=rows, row=row)
        sim = D1Sim(args.onnx, kind, level, cmd, boxes=boxes)
        for t in range(per_row):
          rng = np.random.default_rng(args.seed + 10000 * row + t)
          x0, y0, yaw0 = _spawn(rng)
          sim.reset(x=x0, y=y0, yaw=yaw0)
          outcomes.append(run_episode(sim, seconds))
      _report(label, outcomes)
      continue
    sim = D1Sim(args.onnx, kind, level, cmd)
    outcomes = []
    for t in range(args.trials):
      if args.trials > 1:
        rng = np.random.default_rng(args.seed + 1000 * t + level * 31 + len(kind))
        x0, y0, yaw0 = _spawn(rng)
      else:
        x0 = y0 = yaw0 = 0.0
      sim.reset(x=x0, y=y0, yaw=yaw0)
      outcomes.append(run_episode(sim, seconds))
    _report(label, outcomes)


if __name__ == "__main__":
  main()
