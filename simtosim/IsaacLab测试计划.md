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

- [x] 动作 scale 覆盖：hip 0.25 / thigh 0.6 / calf 0.8，轮 35（DDT_Lab 默认 0.25/5.0）
- [x] 默认姿态：thigh 0.8 / calf -1.5 / hip 0（foot 的 -1.5 偏移对速度控制无影响）
- [x] obs 不缩放、顺序正确；历史 5 帧按 term 分组、每组帧优先（旧→新）、首帧填满
- [x] command 是 body frame 的 vx/vy/yaw-rate；关掉 heading 控制器
- [x] 无非轮碰撞终止、无非法接触终止；保留 70° 摔倒；success 判据按我们的课程
- [x] 地形用盒网格（保留 20 cm 直立面和 0.30 m 踏步）；tread 从 checkpoint config 取
- [x] 摩擦/接触参数差异、执行器模型差异记录在案（见 §8）
- [x] 物理步长 sim dt 0.005 × decimation 4 = 0.02 s（50 Hz）
- [x] 多 env 时地形位置/原点偏移与判据相对出生点的换算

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


## 8. 结果（2026-12-16）

实现：`simtosim/isaaclab/{d1_actor.py,d1_contract_isaac.py,d1_terrain_isaac.py,eval_isaac_d1.py}`。
环境：Isaac Sim 5.1 / Isaac Lab 2.3.2 / DDT_Lab，torch 2.7.0+cu128，RTX 4090。
策略：`logs/d1_v7_tread30_probe/model_60000.pt`（直接加载 `ckpt["actor"]`，tread=0.30）。

### 8.1 对齐过程中修掉的三个问题

1. **观测历史布局（契约 bug）**：torch 版最初把每个 term 的 5 帧按“维度优先”拼
   （`[w0(t-4..t), w1(t-4..t), ...]`），机器人直接塌地（z 0.46→0.20）。
   训练 `push_history` 与已验证的 numpy `D1Observation` 都是**帧优先**
   （`[帧t-4 的 w 维, 帧t-3 的 w 维, ...]`）。修正后正常行走、速度正确。
2. **轮执行器动力学（引擎/资产差异）**：
   - mjlab 训练模型（`robot.xml` + `BuiltinVelocityActuatorCfg`）：
     `<velocity kv=0.5>` + 轮关节 XML `damping=0.5` → `τ = 0.5u − 1.0v`；
   - DDT_Lab stock：URDF `damping=0.005` 被 ImplicitActuator `damping=0.5` 覆盖
     → `τ = 0.5u − 0.5v`；腿的被动 `damping=3.0 / frictionloss=0.589` 也被
     URDF 的 `0.05 / 0.15` + `DelayedPDActuator damping=2.0` 替代。
   - stock 下 flat 三轴 vx 跑到 1.058（err 0.558）；在原生 MuJoCo 里把轮被动阻尼
     去掉也复现 0.98 m/s，确认是轮阻尼而不是观测/动作错误。
   - eval 默认进入 **parity 模式**：轮 implicit damping=1.0、动作目标减半
     （scale 17.5 / clip 25 = `0.5 × clip(35a, 50)`），得到与训练完全相同的
     `τ = 0.5u − 1.0v`；腿 `damping=5.0`（kd 2 + 关节 3 折叠）、`friction=0.589`。
     `--stock-actuators` 可切回 DDT_Lab 原生执行器配置做对比。
3. **地形网格 + 工程问题**：
   - 初始直接输出重叠盒子的全部三角面，up L5 @0.4 只有 1/8（机器人卡在第 5 级
     20 cm 立面并横向偏出）；对 up/down/platform 改成轴对齐并集的**外表面网格**
     （只输出外露面，无内部/共面重叠三角形），up L5 @0.4 升到 5/8（多 seed 合计 17/24）；
     slope/rubble 保留原盒子网格。
   - DDT_Lab 的 reward 配置引用被删掉的 `height_scanner`，`gym.make` 抛错；eval 里
     `cfg.rewards = None`。headless 下 `simulation_app.close()` 可能卡在 `render()`，
     脚本 flush 输出后 `os._exit`。

### 8.2 flat 三轴（cmd 0.5 / 0.2 / 0.3，10 s）

| 引擎 / 配置 | actual vx/vy/wz | 误差 vx/vy/wz |
|---|---|---|
| Isaac Lab（默认 parity 模式） | 0.452 / 0.174 / 0.299 | 0.048 / 0.030 / 0.049 |
| Isaac Lab（`--stock-actuators`） | 1.058 / 0.204 / 0.329 | 0.558 / 0.042 / 0.104 |
| 原生 MuJoCo（`eval_d1.py`） | 0.493 / 0.169 / 0.279 | 0.017 / 0.036 / 0.031 |

### 8.3 地形（tread 0.30，出生扰动 x/y ±0.1 m、yaw ±0.08 rad）

Isaac 为多 env 并行（每 env 一个 16×16 m 赛道 cell），除注明外 8 envs；
rubble 32 envs（每个 env 依次轮换 mjlab 4 行布局 × 8 次出生扰动）。MuJoCo 列为同机
用 `eval_d1.py --seed 0` 重新跑的一组参考。

| 工况 | Isaac Lab（parity） | 原生 MuJoCo |
|---|---|---|
| up L2 @0.4（30 s） | 8/8 | 8/8 |
| up L3 @0.4 | 8/8 | 8/8 |
| up L4 @0.4 | 8/8 | 8/8 |
| up L5 @0.4（seed 0/1/2 各 8 envs） | 5/8, 5/8, 7/8 = 17/24（71%） | 8/8 |
| up L5 @0.3（50 s） | 1/8 | 7/8 |
| up L5 @0.6 | 8/8 | 8/8 |
| down L5 @0.4 | 8/8 | 8/8 |
| slope L5 @0.4 | 8/8 | 8/8 |
| platform L5 @0.4 | 4/8（50%） | 7/8（88%） |
| rubble L5 @0.4（60 s） | 6/32（19%） | 7/32（22%） |
| 直线 flat 0.4/0/0（10 s） | 0.390 / 0.001 / 0.002 | 0.381 / −0.000 / −0.002 |

注：MuJoCo 这组实测 rubble 为 7/32、时间和随机性相关；`simtosim/部署计划.md` 里早先
的 13/32 是另一组试验采样，同协议下跨引擎对照以本表为准。

### 8.4 误差归因

- 契约（obs/action/command/历史）验证一致：reset 后 245 维 obs 与 MuJoCo 初始 obs
  逐元素相同，step0 action 与 ONNX 输出逐元素相同；flat/规则地形（L2–L4、down、
  slope、up@0.6）基本一致。
- 剩余差异集中在 **20 cm 尖边接触临界**：
  - up L5 @0.4/@0.3：轨迹在 ~7 s 前与 MuJoCo 基本重合（x≈2.1, z≈1.32），之后
    PhysX 在最后一级 20 cm 立面/台阶顶部的接触让横向漂移稍大（同 x 处 y 多
    ~0.1–0.2 m），越过 x=5.4 前先触发 |y|>2.7 → 记录为 lateral（不是摔倒/契约崩）。
    0.6 m/s 通过更快所以 8/8。
  - platform（两次跨越 20 cm 台阶）：88% → 50%，同样是尖边接触敏感。
  - rubble：19% vs 22%，与 MuJoCo 持平；相对 mjlab 的 56% 主要是 sampled 布局/试验
    差异（mjlab 原始评测为 20 组不同随机布局的统计）。
- stock 执行器下 flat 明显失真（1.058 vs 0.5），说明**部署到 Isaac Lab 时若沿用
  DDT_Lab 默认轮 damping=0.5，必须先改执行器或重训**；本次训练/部署模型（原生
  MuJoCo 与 ONNX）对应的是 `τ = 0.5u − 1.0v`。

### 8.5 复现命令

```bash
cd /root/gpufree-data/go2w-supermimic
# flat 三轴
/workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_d1.py \
  --headless --task DDT-Velocity-Flat-D1-Play-v0 --terrain-kind flat \
  --vx 0.5 --vy 0.2 --yaw 0.3 --seconds 10 --num_envs 1

# 地形（例：up L5 @0.4，8 envs，出生扰动）
/workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_d1.py \
  --headless --task DDT-Velocity-Flat-D1-Play-v0 --terrain-kind up \
  --terrain-level 5 --vx 0.4 --vy 0 --yaw 0 --seconds 30 \
  --num_envs 8 --spawn-rand 0.1 --seed 0

# rubble 32 envs（4 种布局 × 8 次扰动）
/workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_d1.py \
  --headless --task DDT-Velocity-Flat-D1-Play-v0 --terrain-kind rubble \
  --terrain-level 5 --vx 0.4 --vy 0 --yaw 0 --seconds 60 \
  --num_envs 32 --spawn-rand 0.1 --seed 0

# 对照 DDT_Lab 原生执行器（flat 会跑到 1.06 m/s）
... --terrain-kind flat --stock-actuators
```

日志存于 `simtosim/outputs/isaac/`（gitignore）。

### 8.6 NP3O 同口径 A/B（2026-12-16 完成）

脚本：`simtosim/isaaclab/eval_isaac_np3o.py`；NP3O 策略：DDT_Lab 部署包
`deploy/D1_Rough_2026-11-14_13-57-54/exported/policy.pt`（对应 `model_5500.pt`，
训练任务 `DDT-Velocity-Rough-D1-NP3O-v0`，训练只跑到地形等级 ~0.47/10 后中断）。

同一赛道几何（`terrain_d1` + `D1CourseSubTerrainCfg`，tread 0.30）、同一指令/出生扰动
（x/y ±0.1 m、yaw ±0.08 rad）/成功判据/50 Hz/关闭随机化与执行器延迟；每个策略用
**自己训练一致的执行器 + obs/action wrapper**，分别以各自默认配置评测：

| 工况 | SuperMimic model_60000（§8，parity） | NP3O rough_5500 |
|---|---|---|
| flat 三轴 0.5/0.2/0.3 actual | 0.452 / 0.174 / 0.299 | 0.461 / 0.151 / 0.361 |
| flat 三轴误差 vx/vy/wz | 0.048 / 0.030 / 0.049 | 0.039 / 0.049 / 0.061 |
| up L2 @0.4（30 s） | 8/8 | 8/8 |
| up L3 @0.4 | 8/8 | 8/8 |
| up L4 @0.4（16 cm） | 8/8 | 8/8 |
| up L5 @0.4（20 cm，seed 0/1/2） | 17/24（71%） | **1/8**（7 timeout，mean_x 1.48） |
| up L5 @0.3（50 s） | 1/8 | 2/8 |
| up L5 @0.6（30 s） | **8/8** | **0/8**（8 timeout，mean_x 0.96） |
| down L5 @0.4 | 8/8 | 8/8 |
| platform L5 @0.4 | 4/8（50%） | **8/8（100%）** |
| slope L5 @0.4 | 8/8 | 8/8 |
| rubble L5 @0.4（60 s，32 envs） | 6/32（19%） | **27/32（84%）**，5 timeout，mean_t 18.6 s |

说明与结论：

- NP3O 契约（与部署包 README 一致）：actions 16 维按腿交错
  `[FL_hip, FL_thigh, FL_calf, FL_foot, FR..., RL..., RR...]`；腿 target = default + 0.25·a，
  轮 target_vel = 5.0·a（无 tanh）；obs 57×10（ang_vel×0.25 | gravity |
  cmd×(2,2,0.25) | dof_pos-default（轮置 0，交错序 16）| dof_vel×0.05（16）|
  last_action（16））；`policy.pt` 输入当前帧 (N,57) + 结束于上一控制步的 10 帧历史
  (N,10,57)（与 ROS 部署 `FSMState_RL` 的历史移位顺序一致），由环境
  `observation_manager` 的 `(N,10,57)` buffer 取最新帧并维护历史缓冲。
- 两个策略在平地三轴、down、slope、up≤16 cm 上都稳定；差异出现在两类地形：
  - **20 cm 连续台阶**：SuperMimic 是专门在 v7 20 cm 台阶课程 + 0.30 tread 上
    fine-tune 的，0.6 m/s 8/8；NP3O 训练课程只到 ~0.47/10 档，在 20 cm 第一级
    （x≈1.0–1.5）就停住（timeout 而非摔倒）。
  - **rubble 随机石块 / platform**：NP3O 训练于 Isaac Lab broad rough terrain
    （大量随机起伏接触），rubble 84%、platform 100%；SuperMimic 是盲策略，rubble
    在 mjlab 评测也只有 56%（Isaac 19%），platform 在 PhysX 尖边接触下 50%。
- 两个策略的执行器模型不同（NP3O 用 DDT_Lab stock：轮 `τ=0.5u−0.5v`、腿 kd2；
  SuperMimic parity：轮 `τ=0.5u−1.0v`、腿 kd5）；这是各自训练模型的一部分，不是
  仅靠换执行器就能互换的公平点，详见 §8.1/§8.4。
- 复现：
  ```bash
  /workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_np3o.py \
    --headless --task DDT-Velocity-Rough-D1-NP3O-Play-v0 \
    --terrain-kind up --terrain-level 5 --vx 0.4 --seconds 30 \
    --num_envs 8 --spawn-rand 0.1 --seed 0
  ```
  日志：`simtosim/outputs/isaac/np3o_suite.log`。

### 8.7 原生 Isaac Lab rough 地形 A/B（NP3O 自己的训练地形）

之前 §8.6 是在我们的 D1 v7 赛道上测的；这里用 NP3O 任务自带的
`ROUGH_TERRAINS_CFG`（Isaac Lab 原生 rough 地形：pyramid stairs / inverted stairs /
random grid boxes / random rough / slopes），两边同一份地形网格（`--terrain-kind rough
--rough-max-difficulty X`）：`curriculum=True`、5 行 × `num_envs` 列、`seed=0`、
env 从第 0 行起步朝 +x 行走，30 s 内走完第 0 行并进入第 1 行；`init z=0.60`
（DDT_Lab 原生 D1 spawn）；10 envs、30 s、cmd 0.4/0/0、出生扰动 ±0.1；其余协议同 §8.6。

| 工况（10 envs，30 s，cmd 0.4） | SuperMimic model_60000 | NP3O rough_5500 |
|---|---|---|
| rough 难度 0–0.2：存活/摔倒 | 10/10 / 0 | 10/10 / 0 |
| rough 0–0.2：实际 vx/vy/wz | 0.305 / 0.001 / −0.005 | 0.379 / 0.004 / −0.007 |
| rough 0–0.2：误差 vx/vy/wz | 0.118 / 0.028 / 0.051 | **0.033 / 0.019 / 0.031** |
| rough 0–0.2：mean_x | 9.01 m | 10.97 m |
| rough 难度 0–1：存活/摔倒 | 10/10 / 0 | 10/10 / 0 |
| rough 0–1：实际 vx/vy/wz | 0.352 / 0.004 / −0.005 | 0.380 / 0.005 / −0.008 |
| rough 0–1：误差 vx/vy/wz | 0.098 / 0.036 / 0.068 | **0.037 / 0.023 / 0.037** |
| rough 0–1：mean_x | 9.93 m | 10.90 m |

结论：在 Isaac Lab 原生 rough 地形上两边都全程不摔（10/10），但 NP3O 的
速度跟踪明显更好（vx 误差 0.03–0.04 vs 0.10–0.12，前进距离多 ~1–2 m），符合它
就是在 rough 地形 + 速度跟踪奖励上训练出来的；SuperMimic 也能稳定通过但跟踪偏慢。

相关视频（chase cam 960×720@50fps，30 s / 1500 帧，经典 Shingles 地面 +
绿/蓝速度箭头）：
- `simtosim/outputs/native_rough_np3o.mp4`
- `simtosim/outputs/native_rough_supermimic.mp4`

复现（例）：
```bash
/workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_np3o.py \
  --headless --task DDT-Velocity-Rough-D1-NP3O-Play-v0 --terrain-kind rough \
  --rough-max-difficulty 1.0 --vx 0.4 --seconds 30 --num_envs 10 --spawn-rand 0.1 --seed 0
# SuperMimic 同一地形：把脚本换成 eval_isaac_d1.py（--task DDT-Velocity-Flat-D1-Play-v0）
```

### 8.8 交互式可视化（本地窗口 + Tk 控制面板）

```bash
# 终端 1：Isaac Sim GUI（36 个赛道预生成在一个世界里，切换=瞬移，不重建场景）
cd /root/gpufree-data/go2w-supermimic
/workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_d1.py \
  --task DDT-Velocity-Flat-D1-Play-v0 --interactive --terrain-kind up \
  --terrain-level 5 --vx 0.6 --vy 0 --yaw 0 --seconds 0 --spawn-rand 0 --follow-cam

# 终端 2：Tk 控制面板（系统 python3）
/usr/bin/python3 simtosim/isaaclab/viewer_panel.py
```

面板可实时改：地形 6 种 + 等级 0–5、vx/vy/wz 滑块与 0.3/0.4/0.6/1.0/Stop 预设、
实时 Actual 速度/位置显示、暂停/继续、重置本关、跟随相机（左右/俯仰/距离滑块；
关闭跟随可用 Isaac Sim 视口鼠标自由看）、退出。IPC 走 `/tmp/isaac_d1_control.json`
与 `/tmp/isaac_d1_status.json`，不影响无头评测。

画面与调试可视化：
- GUI（非 `--headless`）自动启用经典 Isaac Lab 外观：DDT_Lab 原版灯光 + `Shingles_01` 灰砖地面材质
  （材质与贴图缓存在 `simtosim/outputs/isaac/classic_assets/`，取自 `~/.cache/ov`；缺失时退回灰色
  PreviewSurface）。无头评测不变。
- 开启 `base_velocity` 的 `debug_vis`：绿色箭头 = 指令 xy 速度，蓝色箭头 = 当前实际 xy 速度
  （Isaac Lab 标准可视化；面板改速度时箭头同步变化）。
- 重开后如果面板没出现：`/usr/bin/python3 simtosim/isaaclab/viewer_panel.py`。

无头视频录制（chase-cam 960×720@50fps，model_60000，经典 Shingles 材质 + 绿/蓝速度箭头）：

```bash
/workspace/isaaclab/isaaclab.sh -p simtosim/isaaclab/eval_isaac_d1.py \
  --headless --enable_cameras --task DDT-Velocity-Flat-D1-Play-v0 \
  --terrain-kind up --terrain-level 5 --vx 0.6 --vy 0 --yaw 0 \
  --seconds 30 --num_envs 1 --spawn-rand 0 --seed 0 \
  --video simtosim/outputs/up_L5_0.6_isaaclab.mp4
```

同工况原生 MuJoCo 视频（`simtosim_d1.py --video`，已修正为后方 chase cam）：
`simtosim/outputs/up_L5_0.6_mujoco.mp4`（610 帧，success 12.2 s）；
Isaac Lab：`simtosim/outputs/up_L5_0.6_isaaclab.mp4`（600 帧，success 12.0 s）。

### 8.9 未做 / 下一步

- 真机 / `ddt_ros2_control` 部署 wrapper（57×10 或我们把 SuperMimic 映射到 57×10/scale 35）。
