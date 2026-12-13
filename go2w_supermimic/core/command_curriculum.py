"""Velocity ranges scheduled in learner iterations, independent of sim substeps."""
STAGES = (
  (0, (-.3,.8), (-.2,.2), (-.8,.8)),
  (1000, (-.5,1.), (-.4,.4), (-1.,1.)),
  (2500, (-.8,1.5), (-.6,.6), (-1.5,1.5)),
  (5000, (-1.5,1.8), (-.8,.8), (-2.,2.)),
  (7500, (-2.,2.), (-1.,1.), (-3.,3.)),
)

# D1 keeps the deployment wheel action scale (5 rad/s → ~0.44 m/s), so the
# command space is narrower and lateral/yaw are introduced gradually.
D1_STAGES = (
  (0, (0.15,0.30), (-.05,.05), (-.10,.10)),
  (5000, (0.15,0.40), (-.10,.10), (-.20,.20)),
  (10000, (0.15,0.45), (-.15,.15), (-.35,.35)),
)


def set_command_stage(cfg, iteration, stage=None, robot="go2w"):
  stages = D1_STAGES if robot == "d1" else STAGES
  index = stage if stage is not None else max(i for i, item in enumerate(stages) if max(0,iteration) >= item[0])
  _, x, y, yaw = stages[index]
  cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z = x, y, yaw
  return index
