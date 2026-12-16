# D1 策略在 Isaac Lab 的 sim-to-sim 测试计划

> 目标：把 MuJoCo 原生部署策略（`logs/d1_v7_tread30_probe/model_60000.pt` / `.onnx`）
> 通过一个独立的 wrapper 放进 **DDT_Lab 的 Isaac Lab（PhysX）D1 环境**里运行，
> 做跨引擎一致性检查 + 与 NP3O 的同口径 A/B。
> **不改 DDT_Lab 的训练代码**；新增脚本全部放在 `simtosim/isaaclab/`。

## 0. 现状盘点（DDT_Lab 里已有的东西）

- Isaac Lab 包：`/root/gpufree-data/DDT_Lab/source/ddt_lab/ddt_lab`
  - D1 任务：`DDT-Velocity-Flat-D1-v0`、`DDT-Velocity-Rough-D1-v0`（及 `-Play-v0`），
    注册在 `tasks/manager_based/locomotion/robots/d1/__init__.py`；
  - NP3O 任务：`DDT-Velocity-Rough-D1-NP3O-v0` 等；
  - 回放脚本：`scripts/np3o/play.py --task ... --checkpoint ...`。
- D1 资产：`assets/ddt_robot.py` 的 `DDT_D1_CFG`
  （`ddt_ros2_control/urdfs/d1_description/urdf/robot.urdf`，与我们的 MJCF 同源）；
  默认姿态 `thigh 0.8 / calf -1.5 / hip 0`；`foot_joint` 默认 -1.5（轮是连续关节，
  qpos 偏移不影响速度控制）。
- NP3O 模型：`logs/np3o/d1_rough/2026-11-14_13-57-54/model_5500.pt`，
  已导出 `exported/policy.onnx` 与 `exported/policy.pt`。
- **关键差异（必须覆盖，否则不是同一个策略）**：
  - DDT_Lab `base_env_cfg.py` 的动作 scale：腿全部 **0.25**、轮 **5.0**；
    我们的策略是 **hip 0.25 / thigh 0.6 / calf 0.8**、轮 **35**。
  - DDT_Lab 的内置 policy obs 带缩放（如 `base_ang_vel scale=0.25`、`joint_pos scale=(2,2,0.25)` 等），
    与我们的 245 维契约不同 → **不要复用它的 obs group**，在 eval loop 里自己拼。
  - DDT_Lab 地形是 Isaac Lab 的 `ROUGH_TERRAINS_CFG`，不是我们的 6 类课程。

## 1. 测试目标与验收

| 阶段 | 内容 | 验收参考（MuJoCo 原生 `simtosim/eval_d1.py`） |
|---|---|---|
| A | 离线观测/动作对拍 | 同一姿态下 245 维 obs 一致；ONNX 与 .pt 一致（2.2e-6） |
| B | flat 三轴 0.5/0.2/0.3 | 误差与 MuJoCo 的 0.017 / 0.036 / 0.031 同量级 |
| C | L5 地形：up/down/platform/slope/rubble × 0.3/0.4/0.6 | MuJoCo：up L2–L5 100%、down 100%、slope 100%、platform 18/24 (75%)、rubble 13/32 (41%)；mjlab：platform 90.6%、rubble 56% |
| D | 与 NP3O 同口径 A/B | 同一地形/指令/成功判据下比较成功率与速度误差 |
| E | 误差归因与记录 | 差异逐项对照 checklist，区分契约 bug 与引擎差异 |

## 2. 契约（逐项对齐）

### 观测（单帧 49 → 5 帧 term-major 245）

1. `base_ang_vel` 3：body frame，rad/s，**不缩放**
2. `projected_gravity` 3：body frame
3. `joint_pos - default_pose` 12：顺序 FL/FR/RL/RR × hip/thigh/calf，不缩放
4. `joint_vel × 0.05` 12（只取 12 个腿关节）
5. `last_action` 16：上一步 actor 输出（tanh 后），首步为 0
6. `command` 3：`vx, vy, wz`，body frame

历史：5 帧，**term-major**（每个 term 的 5 帧连续拼接，旧的在前），首帧填满历史。

### 动作（16 = [12 腿][4 轮]）

- 腿：`target = default + [hip 0.25, thigh 0.6, calf 0.8] × a`（位置控制）
- 轮：`target_vel = 35 × a` rad/s（±35；clip ±50 不触发）
- 时序：观测里看到的是上一步 action；控制周期 0.02 s（50 Hz）。

### 执行器 / 物理（与训练尽量一致）

- 腿：kp 60 / kd 2 / effort 60 / armature 0.0535；XML 关节 damping 3.0 / frictionloss 0.589
- 轮：velocity actuator kd 0.5 / effort 12；轮关节 damping 0.5
- 轮半径 0.087 m；出生高度 0.46 m（down 赛道 0.46 + 5h）
- MuJoCo 轮-地摩擦 0.4（wheel priority），地面 1.0（Isaac Lab 用近似值并在结果中记录）

## 3. 落地方案（脚本都在 `simtosim/isaaclab/`，不动 DDT_Lab 源码）

- `d1_actor.py`：把 `Actor` / `RunningNorm`（约 50 行纯 PyTorch）从
  `go2w_supermimic/core/policy.py` + `world_model.py` 复制出来，直接
  `load_state_dict(ckpt["actor"])`；避免跨环境导入 mjlab 依赖。
  （或者在 Isaac Lab 的 python 里装 onnxruntime 跑 `model_60000.onnx`。）
- `d1_contract_isaac.py`：从 Isaac Lab 的 `robot.data` / 命令构造 49 维帧 + 5 帧历史；
  动作映射函数（腿 default+scale、轮 35×a）。
- `build_course_usd.py`：用 `terrain_d1.course_boxes` / `all_course_boxes` 的盒子列表
  生成 OBJ/USD 静态碰撞网格（**不要用低分辨率高度场**，会抹平 20 cm 立面和 0.30 m 踏步）；
  在 Isaac Lab 里以 fixed mesh 加载在原点（机器人出生在 (0,0) 朝 +x）。
- `eval_isaac_d1.py`：无头评测脚本。
  - 构造 DDT_Lab D1 任务的 cfg 副本并覆盖：
    - 动作 scale：`hip 0.25 / thigh 0.6 / calf 0.8`，轮 `35`，`use_default_offset=True`
    - 资产执行器：对照 MJCF 核对/设置 kp/kd/effort/armature/damping
    - 关掉 events 随机化（com/friction/encoder bias/push 等）、关掉奖励
    - 关掉非轮碰撞终止 / 越界终止；保留摔倒（倾角 > 70°）与超时
    - 命令固定为 body frame `(vx, vy, wz)`，关闭 heading 控制器（或把 heading 转成 yaw rate）
    - 控制 50 Hz（sim dt × decimation = 0.02）
  - 每个 case：reset（可加 x/y ±0.1、yaw ±0.08 扰动）→ 循环：拼 245 维 obs →
    actor → `env.step(action)` → 读根位姿/速度 → 按我们的 course 判据记
    success（相对出生点 x > 5.4 且 |y| < 2.7）/ lateral / fall / timeout。
  - 输出表格：与 MuJoCo 参考并排。
- `eval_isaac_np3o.py`：同一地形/指令/成功判据下跑 NP3O
  （`model_5500.pt` / `exported/policy.onnx`，用它自己的 obs/动作 wrapper），
  输出同样的成功率与速度误差，做同口径对比。

## 4. 测试步骤（先便宜后贵）

0. **资产/契约核对**：读 `DDT_D1_CFG`、`base_env_cfg.py` 确认 URDF 转换是否
   `merge_fixed_joints`、质量/惯量/COM、轮半径、执行器限幅、默认姿态。
1. **离线对拍**：Isaac Lab reset 后取关节状态/速度/重力/角速度，用
   `d1_contract_isaac` 拼 245 维，与 MuJoCo 同一初始状态的 obs 对比；再前向比较
   action（同时验证 `.pt` 与 `.onnx`）。
2. **flat 三轴**：cmd (0.5, 0.2, 0.3)，10 s，1 env；和 MuJoCo 的 0.017/0.036/0.031 对比。
3. **单地形冒烟**：up L5 @0.4（MuJoCo 参考 100%）；4–8 envs。
4. **L5 五地形全量**：up/down/platform/slope/rubble × 0.3/0.4/0.6 + 出生扰动；
   32–64 envs；记录成功率、vx/vy/wz 误差、摔倒率。
5. **NP3O A/B**：同地形、同指令、同指标；参考 NP3O 训练日志
   `error_vel_xy ≈ 0.595`、`error_vel_yaw ≈ 0.453`、rough level 5.88/9。
6. **归因与记录**：每个差异按 checklist 排查后写进本文档的“结果”小节。

## 5. 风险 / 检查清单

- [ ] 动作 scale 覆盖：hip 0.25 / thigh 0.6 / calf 0.8，轮 35（DDT_Lab 默认 0.25/5.0）
- [ ] 默认姿态：thigh 0.8 / calf -1.5 / hip 0（foot 的 -1.5 偏移对速度控制无影响）
- [ ] obs 不缩放、顺序正确；历史 term-major、首帧填满
- [ ] command 是 body frame 的 vx/vy/yaw-rate；关掉 heading 控制器
- [ ] 无非轮碰撞终止、无非法接触终止；保留 70° 摔倒；success 判据按我们的课程
- [ ] 地形用盒网格（保留 20 cm 直立面和 0.30 m 踏步）；tread 从 checkpoint config 取
- [ ] 摩擦/接触参数差异（穆乔摩擦 0.4 vs PhysX 组合规则）、执行器模型差异（armature/
  frictionloss/关节 damping）记录在案
- [ ] 物理步长（PhysX 常见 1/120 或 1/200）与控制 50 Hz 的 decimation 对应
- [ ] 多 env 时地形位置/原点偏移与判据相对出生点的换算

## 6. 预期与判读

- flat / up / down / slope 属于“规则地形”，跨引擎应基本保持；
- **platform、rubble 是接触临界场景**，PhysX 与 MuJoCo 的接触模型不同，成功率
  预期有 10–30 个百分点的偏差；如果某地形**完全崩**，优先查契约（scale/obs/command/
  终止），而不是先归因于物理差异；
- NP3O 的 obs（57×10）与无 tanh 动作与我们不同，A/B 时各用各自 wrapper，只比较
  成功率、速度误差、摔倒率，不做权重/结构层面的比较。

## 7. 输出物

- `simtosim/isaaclab/` 下的脚本；
- `simtosim/outputs/isaac/` 的评测表格/日志（由 `.gitignore` 忽略）；
- 本文档的“结果”小节 + `simtosim/部署计划.md` 的链接。
