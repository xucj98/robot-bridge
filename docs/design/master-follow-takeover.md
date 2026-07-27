# 主臂影随与无缝接管

> 设计提案（2026-07-25）。基于 as-built 的
> [master-takeover.md](master-takeover.md)（历史提案）与
> [takeover-state-machine.md](takeover-state-machine.md)（状态机现状）。
>
> **实施状态（2026-07-27）**：Phase 1（影随 + 一键无缝接管 + 常驻 ROS2
> 通道）已实现并保留。**Phase 2（偏离检测自动接管）已实现、实机验证
> 失败后整体回退**，实测结论见 §6"实机验证结论"——本文档 Phase 2
> 相关章节（偏差遥测、判定、触发器表中的"偏离检测"行）保留作设计
> 存档，不再对应代码。
>
> **后续（2026-07-27，同日）**：切换模式时**清空动作队列**
> （`clear_actions`，主从两臂），推翻了 §6 里"不引入清队列语义"的决策；
> 并新增动作来源遥测 `/robot_bridge/action_source` 录进 mcap。见 §8。

## 1. 背景与目标

当前接管流程（`OpenPiTakeoverScheduler._enter_teleop`）：

```
读 slave pose → master set_mode(end_pose) → TOPPRA 对齐（blocking，数秒）
→ master set_mode(teleop 重力补偿) → start_state_push → 遥操
```

痛点：**按下 t 之后要等主臂 TOPPRA 移动到从臂位置才能接管**，全程数秒。
自主运行出问题需要人介入时，这几秒里从臂停在原地（残余 chunk 走完），
操作员干等。

目标：

1. **影随（follow）**：自主运行时主臂始终同步跟踪从臂轨迹，任意时刻
   主臂都已经"对齐好了"。
2. **一键无缝接管**：接管时跳过对齐，只做模式切换（end_pose → 重力补偿）
   + 启动遥操推流，秒级完成。
3. **偏离检测自动接管**（可选开启）：影随时若主臂实测位姿持续偏离指令
   目标——说明有外力（人手抓住主臂/障碍），自动触发接管，连按键都省掉。

两个方案不是二选一：**影随是共同的基础设施**，"scheduler 一键切换"和
"偏离检测"只是两种触发器（外加第三种可选触发：主臂夹爪扳机）。
建议先做影随 + 一键切换（Phase 1），偏离检测在其上叠加（Phase 2）。

## 2. 方案总览

### 核心思路：master 变成"另一个 x1pro"

master controller 的执行路径重构为与 slave 相同的
**统一 action buffer + 常驻 exec worker** 结构：`execute` 收 chunk、
本地分配时间戳入 buffer，worker tick 采样插值 `set_end_pose`。
之后一切都是这个接口的填充策略：

- **follow 镜像**：scheduler 每次给 slave `execute` 一个 chunk，随即把
  同一份 actions 原样再 `execute` 给 master（同名同格式命令）。两端用
  同一算法独立分配时间戳（`base = max(now, last_queued_ts)`），chunk
  背靠背到达（相差 ~ms），时间线天然对齐——**主从近乎零滞后同步执行
  同一条轨迹**。
- **对齐**：scheduler 侧生成限速插值轨迹（它本来就有双方位姿），
  `execute(blocking)` 发给 master。**TOPPRA 整个移除**——slave homing
  本来就是纯 linspace 分段 + execute，对齐照抄即可。
- **homing**：master 内部读自身位姿 → 生成限速轨迹到零位 →
  `self.execute(blocking)`（接口不变，实现同上）。

**概念分层**：master 上没有"是否 follow"的概念——它只有模式：
`end_pose`（可以发 chunk 命令让它移动）、`teleop`（重力补偿，可被人手
轻松拖动）、`idle`。**影随（follow）是 scheduler 的编排概念** =
"master 处于 end_pose + scheduler 持续镜像转发 chunk"。同理，master
上报的偏差遥测只是机械信号（指令与实测持续偏离），把它解读为
"操作员要接管"是 scheduler 的事。

> 与 [conventions.md §6](conventions.md) 的已知 seam（"master 本质是
> 输入设备而非执行器"）的关系：本设计给 x1pro master 增加了执行器
> 一面（它物理上确实可被驱动），但这是 x1pro master 的设备特性，不是
> 输入设备的共性——将来的 VR master 不可被驱动，影随对它不存在也
> 不需要（VR 无对齐问题）。按约定不为它预留开关或抽象，VR 落地时
> 再决定编排差异放在哪（大概率是交互层）。

因此 follow 的启停不需要新命令：**`set_mode("end_pose")` 即可执行态**
（ROS2 mode 19 + 打开 worker 门控），**`set_mode("teleop"/"idle")` 即
退出**（清空 buffer + 关闭门控）。偏差遥测走 UDP 推送，上报地址用现有
`configure` 命令下发。**master 的 wire surface 零新增命令。**

### 数据通路

```
── autonomous（follow 开启）──────────────────────────────────

  Policy ──WS──▶ Scheduler ──TCP execute──────▶ Slave (exec_worker)
                     │
                     └──TCP execute（同一份 exec_actions 镜像）──▶ Master
                        (统一 buffer + worker：tick+插值 set_end_pose，
                         ROS2 mode 19，忽略 gripper)
                                                  │
                     Scheduler ◀──UDP deviation_report（err 遥测）─────┘

── teleop（现有路径，不变）───────────────────────────────────

  Master ──UDP state push──▶ Scheduler（gripper 映射）──UDP──▶ Slave
```

### 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| follow 目标来源 | **scheduler 镜像转发 exec_actions**，不引入 slave→master 状态推流 | slave 端零改动、无新网络通路；action 是未来时间戳，master 提前拿到轨迹、与 slave 同步执行（实测推流方案 master 固有滞后 ~50–100ms）；自主模式下 slave 的全部运动都来自 scheduler，homing 也由 scheduler 显式编排（见 §4.3），没有遗漏路径 |
| 镜像用 TCP 不用 UDP | 复用现有 `_master_client` WS 连接，命令就是 `execute` | chunk 频率 ~1Hz，一次 RPC 几 ms 可忽略；丢一个 chunk 会让主臂停一整段（~0.75s）再跳变，可靠性在这里是对的 |
| master `execute` 语义 | **从"TOPPRA 对齐到目标点"改为 x1pro 同款 chunk 执行**（破坏性变更，调用方仅 scheduler 和测试，一并迁移） | 一个接口统一承载 follow / 对齐 / homing 三种填充；与 slave 对称，心智负担最小 |
| TOPPRA | **移除** | 对齐/homing 用限速线性插值生成轨迹（slave homing 已是此做法）；时间最优在这里不是需求。实测长距离扫掠不够平滑再考虑加回 |
| follow 启停 | scheduler 侧概念，master 无感知；对 master 只是 `set_mode`：`end_pose` = 可执行态，`teleop`/`idle` = 退出（内部清 buffer + 门控） | 不新增命令；master 保持"模式 + chunk 执行器"的单纯角色 |
| master 时间戳 | master 收到 chunk 后本地分配（同 slave 算法） | 不需要跨机时钟转换（无 DelayEstimator）；两边独立时间线靠"同时收到 chunk"对齐，LAN 上偏差 ~ms |
| gripper | **不跟随** | master 夹爪是按钮行程（0-1），物理上不可驱动；worker 只发双臂 pose，chunk 里的 gripper 列忽略 |
| 偏差测量与判定的分工 | **master 只测量上报 err**（指令目标 vs 实测位姿的距离，两个量都在它手里）；**阈值 + 持续时间判定在 scheduler**（策略） | 测量是物理量归 master；"多大偏差、持续多久算要接管"与 `auto_takeover` 开关是同一组策略旋钮，集中在 scheduler 配置，且可像 `set_gripper_map` 一样从 UI 实时调；master 端无判定状态机、无阈值配置 |
| 偏差上报 | UDP `deviation_report` 遥测：end_pose 模式下固定 ~50Hz 推流；发往 scheduler 已有的 master-state ephemeral listener，地址经 `configure` 下发 | 包只有几个 float，50Hz 对 0.3s 持续判定采样充分；fire-and-forget 丢包只是漏采一帧；不新开端口、不新增 TCP 查询命令，UI 状态由 scheduler 缓存最近一条遥测 |
| 进 follow 的初始残差 | 大残差（> `align_skip_threshold`，如 2cm；idle→auto 冷启动、主臂被挪动过）：scheduler 先发对齐轨迹 chunk（blocking）再开始镜像；小残差：直接镜像，worker 软启动 `command = target + offset × decay(t)`（`entry_ramp_s` 默认 0.5s）吸收 | 正常路径（teleop→auto）主从本就同位；大偏差硬 ramp 会甩臂，走限速对齐轨迹 |
| 接管时刻的主从残差 | 接管瞬间 master 与 slave 差最多一个偏离阈值（~3cm），slave 端 50ms jitter buffer 插值自然平滑过去 | 阈值小、buffer 吸收；如实测有顿挫，可在 teleop relay 侧加同款 offset-decay 软启动（备选，先不做） |

### 触发器

| 触发 | 通道 | 状态 |
|------|------|------|
| 键盘 `t` / UI set_mode | 现有 | Phase 1 后即为"无缝" |
| 偏离检测 | master worker → UDP deviation_report(err) → scheduler 阈值+持续判定 → 自动 `_set_pending("teleop")` | Phase 2，config `auto_takeover` 默认关 |
| 主臂夹爪扳机（人抓住主臂手柄时自然扣动，行程 > 0.5 持续 200ms） | follow 期间 master 状态流仍在本地可读 | 可选，Phase 3 备选 |

## 3. 接口设计

### 3.1 TCP 命令 — 零新增，一处语义变更 + 一处扩展

| cmd | 变化 | 说明 |
|-----|------|------|
| `execute`（master） | **语义变更**：从"TOPPRA 对齐到 actions 最后一行"改为 x1pro 同款——`{"actions": {"arms": (N,14)}, "blocking"}` 入 buffer 按时间戳执行 | 要求处于 `end_pose` 模式，否则返回 error。gripper 列接受但忽略。旧语义调用方（scheduler `_enter_teleop`、测试）一并迁移 |
| `set_mode`（master） | 接口不变，**内部扩展**：`end_pose` 附带 SDK `set_control_mode(END_POSE)` + 打开 worker 门控；`teleop`/`idle` 清空 buffer + 关闭门控 | 现有实现只调 ROS2 service；SDK control mode 原来在对齐线程里设，收编到这里 |
| `configure`（master） | **扩展**：接受 `deviation_report: {addr, port}`（偏差遥测目的地）| 复用"scheduler 启动时 configure 下发部署参数"的现有模式；不发则不遥测。阈值等判定参数**不**下发——判定在 scheduler |
| `homing`（master） | 接口不变，内部改为：读自身位姿 → 限速线性插值轨迹 → `self.execute(blocking)` | 原实现走 TOPPRA 对齐线程 |
| 其余（`get_obs`、`start/stop_state_push`、slave 全部命令） | 不变 | slave 端零改动 |

### 3.2 UDP 消息（新增 1 种）

| 消息 | 方向 | 说明 |
|------|------|------|
| `{"cmd": "deviation_report", "ts", "err_l", "err_r"}` | master → scheduler | end_pose 模式且已 configure 目的地时固定 ~50Hz 发送。纯测量值，无判定字段——阈值/持续时间判定在 scheduler |

### 3.3 Scheduler 基类钩子（新增 1 个）

`SchedulerBase.run_iteration` 在 robot `execute` 成功后调用
`after_execute(act_req)`（默认 no-op）。takeover scheduler 覆写它做
镜像转发——放在 slave execute **之后**，保证 slave 失败重试时主臂不会
独自前进。

### 3.4 Scheduler 控制面（UI / 状态）

`get_status()` 新增（由最近一条 `deviation_report` 遥测填充；`follow`
是 scheduler 侧概念，master 不感知）：

```python
"follow": {
    "active": bool,          # mode == autonomous（镜像进行中）
    "err_l": float, "err_r": float,
    "auto_takeover": bool,
},
```

`control_actions()` 新增：

| action | args | 说明 |
|--------|------|------|
| `set_auto_takeover` | `{"enabled": bool}` | 运行时开关偏离检测自动接管 |
| `set_deviation_params` | `{"threshold": m, "duration": s}` | 运行时调判定参数（判定在 scheduler，master 无需感知） |

模式集不变（idle / teleop / autonomous），`i/t/a` 快捷键不变。

已定：切出 autonomous 后 err 缓存**不清理**（显示的是影随期间最后
一条遥测）——err 仅在自主运行（影随进行中）有意义，操作员知晓即可，
不为此加清理逻辑。

### 3.5 配置

`configs/scheduler/openpi_takeover.yaml` 新增：

```yaml
params:
  auto_takeover: false         # 偏离检测自动接管（Phase 2，默认关，现场标定后开）
  deviation_threshold_m: 0.03  # 单臂 err 阈值（需大于正常跟踪滞后，见 §6）
  deviation_duration_s: 0.3    # err 持续超阈值多久判定为接管意图
```

**不设 `master_follow` 开关**——影随就是新的常态行为（autonomous =
镜像进行中），不是可选功能；想不出需要禁用它退回旧流程的场景，旧
流程（TOPPRA 对齐）也已删除。影随异常时的退路是切 idle。

`align_skip_threshold`（2cm）、`align_speed`（0.15 m/s）定死为代码常量
——按 conventions §1"能定死就不加参数"：前者是"多近算对齐"的物理事实，
后者是安全速度，都不随任务变；实测需要调再暴露。

`configs/robot_controllers/x1pro_master.yaml` 新增：

**master 端无新增参数**，还删一个：`align_rate_hz` 随对齐线程一起删除。
worker 的 tick 频率与 execute 时间戳间隔都用 base 已有的 `control_hz`
（现状 master 配置里的 `control_hz: 100.0` 是无人消费的僵尸值，本设计
让它获得与 slave 一致的标准含义——"action 执行线程的频率"）。

一致性约束：`control_hz` 同时决定 execute 的时间戳间隔，而镜像 chunk
是 scheduler 按它自己的 control_hz 插值的——**master 的 control_hz 必须
与 scheduler/slave 一致**（否则镜像轨迹变速播放）。这是现有
"scheduler 与 slave control_hz 必须一致"约定（x1pro `handle_configure`
因此拒绝运行时修改）向 master 的自然延伸。

`entry_ramp_s`（软启动时长，0.5s）定死为代码常量——按 conventions
§1"能定死就不加参数"，实测需要调再暴露。

## 4. 各组件修改

### 4.1 Master controller（`x1pro_master/controller.py`）— 主要工作量

内部执行路径重构为 slave 同款结构，删除对齐线程与 TOPPRA：

**常驻 exec worker**（新线程；master 无图像/录制负载，线程即可，不需要
独立进程。启动时建立一次 SDK 连接并常持——取代现在每次对齐 `connect()`
一次的做法）：

```
worker thread @ control_hz（常驻，带门控）:
  0. 门控：仅 end_pose 模式激活时采样发送——防止残留数据在
     重力补偿/idle 模式下发 set_end_pose
  1. sample(now)：buffer 里 before/after 插值得 target
     （无未来数据则 hold——chunk 间隙、scheduler 暂停时天然安全）
  2. 软启动：cmd = target + offset × decay(t)，仅 pose 6 维 ×2，忽略 gripper
  3. set_end_pose(cmd_l), set_end_pose(cmd_r)
  4. 偏差测量（已 configure 遥测目的地时）：
     err = ‖实测 pos(stream buffer 最新) − cmd pos‖，双臂各算
  5. 遥测：deviation_report {err_l, err_r} 固定 ~50Hz（无判定，判定在 scheduler）
```

**接口实现变化**：

```
execute(actions, blocking):     # x1pro 同款（语义变更）
  非 end_pose 模式 → error
  base = max(now, last_queued_ts)
  for i, row: buffer.insert(base + (i+1)*dt, row)
  blocking=True → 等 buffer 走完（同 slave）

set_mode(mode):                 # 接口不变，内部扩展
  end_pose: ROS2 mode 19 + SDK set_control_mode(END_POSE) ×2 + 开门控
  teleop/idle: 清空 buffer + 关门控 + ROS2 mode 2/1

homing():                       # 接口不变，内部重写
  读自身位姿（stream buffer）→ 限速线性插值到零位 → self.execute(blocking)

configure(deviation_report=...):  # 扩展
  记录遥测目的地，创建/关闭 UDPClient
```

`is_idle` 语义随之变为"buffer 无未来动作"（同 slave）。

**常驻 ROS2 切换通道**（`set_mode` 的内部实现，Phase 1）：

现状每次 `set_mode` 都新起 `docker exec + bash + source ×2`（~1–2s，
其中 service call 本身仅 ~0.1–0.2s）。改为：启动时 spawn 一个长命
`docker exec -i <容器> bash`，source 一次；每次切模式向其 stdin 写
`ros2 service call ... ; echo <结束标记+退出码>`，带超时读回结果。

健壮性要求（不留僵尸、失败可回退）：

- **进程回收**：持有 Popen 句柄；shutdown 时 terminate + wait；respawn
  前先 kill + wait 旧句柄。任何路径都不遗留孤儿/僵尸进程。
- **失效检测与自愈**：写入失败 / stdout EOF / 读超时（容器重启、docker
  daemon 重启都会出现）→ kill 旧进程、respawn、重试一次。
- **兜底**：respawn 后仍失败 → 回退到现有的一次性 docker exec 路径
  （保留为 fallback），仍失败才向调用方返回 error。
- **启动不阻塞**：server 启动时预热通道失败只记 warning、走 fallback，
  不阻止 server 起来。

删除：`_align_thread`、`_run_alignment`、`_move_arm_toppra`、
`_set_ros2_mode_raw` 的对齐专用调用、`align_rate_hz`、toppra/scipy
Slerp 依赖。

### 4.2 Takeover scheduler（`scheduler/openpi_takeover.py`）

模式转换钩子改造（旧的 `_enter_teleop` 对齐序列整体删除）：

| 转换 | 动作序列 |
|------|----------|
| 进 autonomous | 原有 auto_starting 逻辑 + **启动影随**：`master.set_mode("end_pose")` → 读双方位姿，残差 > `align_skip_threshold` 则生成限速对齐轨迹 `master.execute(blocking=True)` → 此后每次 chunk 镜像 |
| autonomous 内每次 execute | `after_execute` 钩子：把 act_req 的 actions 原样 `execute` 给 master（非 blocking） |
| 进 teleop | **跳过对齐**（主臂就在从臂位置）→ `master.set_mode("teleop")`（内部清 buffer + 关门控）→ `master.start_state_push(...)`。从 idle 进入且残差大时：先 `set_mode("end_pose")` + 对齐轨迹，再切 teleop——单一代码路径，对齐按需插入 |
| 进 idle | `master.set_mode("idle")`（内部清 buffer，现状语义不变） |

对齐轨迹生成 = scheduler 侧小工具函数：双方 `get_obs` → 每臂位置
linspace（步长按 `align_speed` / control_hz）+ 姿态角线性插值 →
`(N, 14)` chunk。与 slave homing 的 `segment()` 同风格。

**自动接管**：`_on_master_state`（已有的 UDP handler）按 `msg["cmd"]`
分发——`"state"` 走现有 teleop relay；`"deviation_report"` 更新状态缓存
并做**阈值 + 持续时间判定**（`max(err_l, err_r) > deviation_threshold_m`
连续保持 `deviation_duration_s`，中断即重计；50Hz 采样下即 ~15 帧），
判定成立且 `mode=="autonomous"` 且 `auto_takeover` 开启 →
`self._set_pending("teleop")`（幂等，重复触发无害）。chunk 作废、单步门
释放等已由 `_set_pending` 现有机制覆盖。阈值/时长可经 UI
`set_deviation_params` 实时调整（同 `set_gripper_map` 模式）。

**startup**：`master.configure(deviation_report={addr: 本机, port: listener
端口})` 一次下发遥测目的地。

**homing 交互**：homing = 任务重置，**任意模式先降 idle 再执行**
（"h 然后 a"。2026-07-27 修复：此前仅 teleop 先降 idle，autonomous
内 homing 走父类观测时刻路径、模式停留在 autonomous，UI 显示错误——
现在 `_homing` 请求同时挂起 idle 切换，`_do_homing` 兜底强制 idle）。
降 idle 使镜像停止、在飞 chunk 作废，`_call_homing`（主+从并行归零）
在 idle 下运行；归零后主从都在零位，按 a 重进 auto 时残差≈0、对齐
自动跳过，影随直接续上。

### 4.3 Scheduler 基类（`scheduler/base.py`）

`run_iteration` 第 4 步 execute 成功后加一行 `self.after_execute(act_req)`；
基类默认实现为空。

### 4.4 其他

- `robot_bridge/robot/controllers/base.py`：无新增方法（execute/set_mode/
  configure/homing 均已有）；docstring 更新 master 语义。
- as-built 文档同步（实施后）：[architecture.md](architecture.md)
  takeover 小节、[takeover-state-machine.md](takeover-state-machine.md)
  事件×状态矩阵、[x1pro-server.md](x1pro-server.md) 与
  [master-takeover.md](master-takeover.md) 顶部注记（master execute
  语义已变更）、`docs/reference/scheduler-control-ui.md`（补
  `set_auto_takeover` / `set_deviation_params`、follow 状态字段）、
  `docs/reference/robot-server-api.md`（master execute 新语义）。
- Web 控制页（control UI）：follow 偏差实时显示 + auto_takeover 开关。
- 测试：`tests/scheduler/test_openpi_takeover.py` 扩展模式转换序列断言
  （mock master/slave client 记录调用序：进 auto → set_mode(end_pose)
  →（可选对齐 execute）→ 每次 execute 后跟镜像 execute、切 teleop 时
  set_mode → push）；master worker 单测（注入假 chunk/实测流，断言
  插值输出、软启动衰减、门控、err 测量与遥测、set_mode 清队列）；
  scheduler 侧偏离判定单测（注入 err 序列，断言阈值+持续/中断重计时序）；
  master execute 新语义 + homing 重写的单测迁移。

## 5. 状态机增量

对照 [takeover-state-machine.md](takeover-state-machine.md) 的事件×状态
矩阵，新增一列 **follow（主臂影随）**：

| 事件 | follow |
|------|--------|
| idle/teleop → auto | **启动**（set_mode(end_pose)，残差大先发对齐轨迹） |
| auto 内 chunk 执行 | 镜像 execute 到 master（after_execute） |
| auto → teleop | set_mode(teleop) 即停（清 buffer），master 直接进重力补偿，无对齐 |
| auto → idle | set_mode(idle) 即停（清 buffer） |
| 任意切换（2026-07-27 起） | 先 `clear_actions` 主从两臂：在飞队列作废，切换立即生效，见 §8 |
| homing（任意模式） | **先降 idle**（镜像停止、在飞 chunk 作废）再归零；master homing 走自身 execute，之后按 a 重进 auto，残差≈0 自然续上 |
| deviation_report 持续超阈值（新事件，scheduler 判定） | 解读为接管意图，等价于 UI set_mode(teleop)，走 pending mode 机制 |

新事件不引入新状态：偏离判定只是 `_set_pending("teleop")` 的又一个入口，
在飞 chunk 作废、迭代边界生效等语义全部复用。被 drop 的 chunk（单步门、
context epoch 作废）不会到达 `after_execute`，主臂自然不会执行从臂
没执行的轨迹。

## 6. 接管延迟预算与风险

### 延迟预算（一键接管，按 t 到从臂听人指挥）

| 环节 | 现状 | 新方案 |
|------|------|--------|
| 迭代边界等待（pending mode 生效） | ~0.5–1s（get_obs wait + infer） | 同左（不变） |
| 对齐 | **2–5s+**（TOPPRA，距离相关） | **0（跳过）** |
| set_mode(teleop)（ROS2 service call） | ~1–2s（每次 docker exec + source） | **~0.1–0.2s**（常驻通道，Phase 1，见 §4.1） |
| start_state_push | <50ms | 同左 |

**已定决策（2026-07-25）**：常驻 ROS2 切换通道随 Phase 1 实现（它是
接管延迟的最大单项，实现独立）；健壮性要求见 §4.1。

自动接管额外加：偏差持续判定 `deviation_duration_s`（0.3s）。

~~**已定决策（2026-07-25）**：接管在迭代边界生效、从臂走完当前 chunk
残余（合计 ~1s 量级）的响应时间可以接受——**不引入急停/清队列语义**
（那需要 slave 新命令并改变"残余走完"的现有语义），后续有需要再优化。~~
→ **2026-07-27 推翻**：清队列已实现（`clear_actions`），响应时间里
"走完 chunk 残余"这一项归零，见 §8。

### 实机验证结论（2026-07-27，Phase 2 回退依据）

偏离检测自动接管在真机上验证失败，两个失效模式都是下表预警过的
风险（2 和 3），且比预期严重：

1. **快速运动段跟踪滞后直接超过阈值**——影随控制环在从臂高速段的
   err 基线就越过了 0.03m，自主运行中误触发进入接管。要避开它阈值
   得放大到"人抓臂都未必够到"的量级，判定失去意义。
2. **mode 19 伺服对抗太强，主臂拖不动**——操作员想通过抓住主臂表达
   接管意图时，末端伺服全力拉回目标，"费很大力气都拖不动"。靠拖拽
   产生偏差这个交互在物理上不成立。

结论：**放弃偏离检测触发，接管入口只保留键盘 t / UI set_mode**（有
一键无缝接管后本来也不需要拖臂）。如将来重拾自动触发，方向应是不
对抗伺服的信号（如夹爪扳机，§2 触发器表的第三行），而不是位姿偏差。

### 风险与对策

1. **误触发 → 无人扶持的重力补偿主臂缓慢下垂 → 从臂跟随漂移**。
   偏差意味着有物理接触（基本是人手），但仍是最需要警惕的失效模式。
   对策：`auto_takeover` 默认关；阈值/时长现场标定后再开；
   （备选）要求偏差 + 夹爪扳机双条件。
2. **快速运动时跟踪滞后产生假偏差**。follow 控制环有固有滞后，从臂
   高速段 err 基线升高。对策：阈值必须 > 实测最大跟踪滞后——Phase 2
   先只记录 deviation_report 时序日志，跑若干自主任务标定分布后定阈值；
   后续可升级为 EMA 基线 + margin 的自适应判定。
3. **mode 19 下人抓主臂是否安全/是否产生可测偏差**。主臂低扭矩，现有
   对齐流程已在 mode 19 下运行，但"人持续对抗伺服"未验证。上机验证项。
4. **master `execute` 语义破坏性变更**。调用方仅 scheduler 与测试，
   一并迁移；但旧版 scheduler 配新版 master server（或反之）会静默
   错行为——部署时两端同步升级，master 端可在响应里带 `semantics:
   "chunk"` 供 scheduler 启动时校验（防呆，可选）。
5. **对齐/homing 从 TOPPRA 降为限速线性插值**。加速度不再受控（起停
   有阶跃），限速调低可缓解；实测长距离扫掠不平滑再考虑加回梯形速度
   规划（无需 TOPPRA 依赖）。
6. **镜像 chunk 与 slave 执行不同步的边界**：slave execute 失败重试时
   `after_execute` 不触发（放在成功之后），主臂不会独自前进；scheduler
   暂停/单步时两边队列同时断供，各自 hold——语义一致。

### 上机验证清单

- [ ] mode 19 + worker tick（100Hz）跟踪镜像轨迹的滞后量（静/动）
- [ ] 人手抓握 mode 19 主臂：安全性、err 波形、伺服对抗力度
- [ ] 限速线性插值对齐/homing 的平滑度（决定是否要梯形速度规划）
- [ ] teleop→auto→teleop 循环：接管瞬间从臂是否顿挫（决定是否加 relay 软启动）
- [ ] 常驻 docker exec 的 ros2 service call 实测延迟
- [ ] follow 下 homing 编排：迭代边界 → 主从并行归零 → 续跑的完整序列

## 7. 实施阶段

| Phase | 内容 | 交付 |
|-------|------|------|
| 1 | master 执行路径重构：统一 buffer + 常驻 worker、`execute` 改 chunk 语义、`set_mode` 收编门控/清队列 + 常驻 ROS2 切换通道（含 respawn/fallback 健壮性）、homing 重写、删 TOPPRA；`after_execute` 钩子 + scheduler 镜像/对齐轨迹生成 + 进 teleop 免对齐 | 一键无缝接管 ~1s（迭代边界为主）——**已实现，保留** |
| 2 | 偏离检测 + deviation_report 遥测 + `auto_takeover`；err 日志与阈值标定 | ~~抓住主臂即接管~~ **已实现后实机验证失败，回退**（见 §6 实机验证结论） |
| 3 | 切换即清队列（`clear_actions`，主从两臂）+ 动作来源录制（`/robot_bridge/action_source`） | 切换立即生效；mcap 带逐帧来源——**已实现**，见 §8 |
| 4 | （备选）夹爪扳机触发、relay 软启动 | 按需；自适应阈值随 Phase 2 一并放弃 |

## 8. 切换即清队列 + 动作来源录制（2026-07-27）

### 动机

需求是"录制的 mcap 里要有动作来源（teleop / autonomous）"。落进 mcap 只有
一条路：发一个 topic 让 `ros2 bag record` 收。但真正的难点不是 topic，而是
**边界准不准**——按下 t 的瞬间从臂队列里还压着最多一个 chunk（~1s）的自主
动作，30fps 下每次切换约 30 帧的标注是错的。

清队列同时解决两件事：标注边界精确到毫秒，且接管响应从"~1s 后"变成"立即"
（Phase 1 遗留的优化项）。

### 清队列语义

`clear_actions`：**只截断未来**（`ts > now`）。已执行的历史必须留下——它是
`get_obs(master_state_ts)` 喂给模型的动作历史，也是 exec worker 的插值锚点
（第一个 teleop 包从"上次实际下发的位姿"平滑过去，而不是跳变）。截断后机械臂
保持最后一个下发目标。

- **主从两臂都清**：只清从臂会让主臂把镜像的 chunk 跑完、领先从臂，残差越过
  `ALIGN_SKIP_THRESHOLD` 就把无缝接管退化成一次对齐移动。
- **顺序**：`_transition_to` 里先停旧模式的供给（relay 停、在飞 chunk 作废），
  再清，再进新模式——否则在途 UDP 包会把队列重新填上。
- **跨进程**：x1pro 的 exec worker 在独立进程持有自己那份 buffer，截断以
  `(cut_ts, None)` 标记走同一条 mp.Queue 下发，FIFO 保证截断前入队但未 drain
  的动作也被丢弃。master 的 worker 是线程、共享 buffer，直接截。

物理上限：teleop 包带 jitter buffer 延时入队，与前一段的插值过渡重叠几十毫秒。
这段混合无法消除，也无需消除。

### 动作来源遥测

`/robot_bridge/action_source`（`std_msgs/msg/String`，`idle`/`teleop`/
`autonomous`/`unknown`）。判定归属仍按 conventions §2：**scheduler 持有任务
语义**（模式即来源），robot 只负责发布——新增命令 `set_action_source`，而不是
让 robot 从"动作走 TCP 还是 UDP"反推（对齐轨迹和 homing 也走 `execute`，会误标）。

发布器：recorder 容器内的常驻 rclpy 进程，从 server 启动就以 2 Hz 心跳发布。
心跳不是冗余——`ros2 bag record --topics` 要求 topic 在录制开始时已存在，且第
一次切换之前的帧也要有值。健壮性契约与 `ros2_channel` 一致（respawn、kill+wait
不留僵尸、spawn 失败只 log 一次）。为什么不用 `ros2 topic pub`：每次改值要重启
进程，~1s 启动开销正好糊掉这条遥测唯一在意的切换边界。

转换侧：`action_source` 是**阶跃信号**，用「≤ 帧时间的最后一条」对齐而不是
nearest-neighbor（后者会让切换点提前半个心跳生效）。旧包无此 topic → `unknown`。
