# 架构设计

> 与代码同步维护的 as-built 文档；批量接口与命令派发核对于 2026-12-25。

## 概述

本系统使用**三服务架构**将训练好的 VLA 策略（如 Pi0）部署到物理机器人或仿真环境：Policy Server、Robot Server、Scheduler。三者通过共享的传输层（`robot_bridge.transport`）通信。Takeover 模式下还有第四个进程：主臂（master）作为又一个 Robot Server 实例运行。

```
┌──────────────────────┐       ┌─────────────┐        ┌──────────────────────┐
│   Policy Server      │       │  Scheduler  │        │   Robot Server       │
│   (cloud / GPU)      │       │  (edge)     │        │   (robot / device)   │
│                      │       │             │        │                      │
│  robot_bridge.       │       │ robot_bridge│        │  robot_bridge.       │
│  policy.server       │       │ .scheduler  │        │  robot.server        │
│                      │       │             │        │                      │
│  ├─ load checkpoint  │◄──────┤ main loop:  ├───────►│  ├─ controller       │
│  ├─ Pi0 inference    │ infer │  obs req    │  obs   │  │   (x1pro, ...)    │
│  ├─ get_metadata     │       │  state seq  │        │  ├─ sensor streams   │
│  ├─ WebSocket Server │       │  interp     │◄───────│  │   cams/pose/grip  │
│  │                   │──────►│  phase/     │ execute│  ├─ action queue     │
│  └─ PolicyBackend    │ action│  prompt     │        │  │  (= master hist)  │
│                      │       │             │        │  └─ 100Hz exec       │
│                      │       │             │        │      thread/process  │
└──────────────────────┘       └─────────────┘        └──────────────────────┘
         ▼                                                       ▼
         └────────── robot_bridge.transport ─────────────────────┘
```

## 设计原则

1. **高频控制留在本地** — Robot Server 内部以 `control_hz`（默认 100Hz）消费动作队列，避免 WiFi 抖动。
2. **网络只传观测和动作序列** — 图像和状态走网络，高频控制命令不走。
3. **业务逻辑在 Scheduler** — Robot Server 和 Policy Server 是无业务逻辑的薄服务。
4. **对称传输层** — scheduler↔policy 和 scheduler↔robot 使用同一 `robot_bridge.transport` 层。
5. **可插拔后端** — Policy backend（openpi 等）和 robot controller（真实、mock、数据集回放）可互换。
6. **端口是 CLI 参数** — 各服务端口/URL 通过命令行传入，默认值取 `RB_*` 环境变量，不写进 config yaml。

---

## 组件设计

### 1. Policy Server (`robot_bridge.policy.server`)

**运行环境**: openpi (Python 3.11, JAX + CUDA)

**职责**:
- 直接加载 Pi0 模型 checkpoint（不需要 openpi 的 `serve_policy.py`）
- 响应 `infer`：obs dict 交给 `backend.infer(obs)`，返回 actions（显式 `cmd`，未知命令报错）
- `infer_batch` 将有序的观测列表交给支持批量推理的后端，按相同顺序返回动作。两种推理请求共用互斥锁。
- `get_metadata` 返回 checkpoint 的训练信息。OpenPI 还提供 `policy_dir`、`openpi_commit` 和 `policy_bridge_commit`，详见[策略服务接口](../reference/policy-server-api.md)。
- 无状态 — 不含业务逻辑

**Backend 接口**:
```python
class PolicyBackend:
    def infer(self, obs: dict) -> dict:
        """输入: {images, state, prompt} → 输出: {actions}"""
```

支持批量推理的后端还实现 `infer_batch(observations) -> np.ndarray`，输出为 `[批量大小, 预测步数, 动作维数]`。

当前实现（`policy/server.py` `_BACKENDS`）: `openpi`（进程内加载 checkpoint）、`mock`、`move`。

**启动**:
```bash
python scripts/run_policy_server.py \
    --config configs/policy_backends/openpi.yaml \
    --overrides params.policy_dir=/path/to/checkpoint/
# --port 默认取 RB_POLICY_PORT，否则 8000
```

### 2. Robot Server (`robot_bridge.robot.server`)

X1 Pro 在 sdk_robot 环境运行。Table-1000 使用安装了 robot-bridge 的仿真环境。

服务自身处理 `get_log`，其余 WebSocket 命令只派发到 controller 的 `handle_{cmd}(request)`。
普通方法只能由进程内调用。默认 `dispatch_request` 在请求线程中处理，Table-1000 将请求转交 Kit 主线程。

**职责**:
- 响应 `get_obs`: 按时间戳查询相机图像 / 双臂末端位姿 / 夹爪；支持 `wait_condition`（如 `action_queue_remaining`）在同一次调用里先等待再观测
- 响应 `execute`: 接收动作序列，打上时间戳压入执行队列
- controller 拥有执行队列与执行线程/进程，以 `control_hz` 逐帧执行，不阻塞观测采集（x1pro 的具体三进程结构见 [X1 Pro Server](x1pro-server.md)）
- 若 controller 实现了 `on_udp`（目前仅 x1pro 从端），同时监听 UDP 端口（= TCP 端口 + 1）接收 teleop 状态流；其他 controller 不开 UDP 监听

**Controller 接口**（`robot/controllers/base.py`）:
```python
class RobotControllerBase:
    control_hz: float = 100.0
    def get_obs(self, slave_state_ts, master_state_ts, image_ts,
                image_format, wait_condition) -> dict
    def execute(self, actions: dict[str, np.ndarray], blocking: bool)
    def is_idle(self) -> bool
```

当前实现（`robot/server.py` `_CONTROLLERS`）: `x1`（turtle2，容器内 ROS1 直控）、`x1pro`（真实机器人）、`x1pro_master`（主臂）、`x2robot_offline`（数据集回放）、`mock`（本地测试）、`table1000`（批量仿真）。

**启动**:
```bash
# 真实机器人
python scripts/run_robot_server.py \
    --config configs/robot_controllers/x1pro.yaml \
    --overrides params.sdk_url=x2://<x2robot-sdk-ip>:50051

# Mock 模式（无物理机器人）
python scripts/run_robot_server.py --config configs/robot_controllers/mock.yaml
# --port 默认取 RB_ROBOT_PORT，否则 9000；UDP 端口 = TCP 端口 + 1
```

### 3. Scheduler (`robot_bridge.scheduler`)

**运行环境**: robot-bridge (Python 3.12, numpy/scipy/websockets/msgpack，不需要 openpi, x2robot sdk)

**职责**:
- 通过 `robot_bridge.transport` 连接 Policy Server 和 Robot Server（takeover 模式再加主臂）
- 运行主循环（见下节）
- 状态序列构建（history + current + future；master 历史由 robot server 的动作队列按时间戳提供，scheduler 不自己维护）、`move_steps` / `latency_step` 控制、动作插值（control_hz / policy_hz）、phase/prompt 上下文

**子类接口**（`scheduler/base.py`，基类负责连接、主循环、键盘监听、录制、控制面）:
```python
class SchedulerBase:
    def init_state(self)
        """连接建立、拉取 policy metadata 后调用，初始化内部状态。"""

    def build_obs_request(self) -> dict
        """构建 get_obs 请求：查询哪些时间戳字段、可选 wait_condition。"""

    def build_policy_obs(self, robot_obs: dict) -> dict
        """将机器人观测转换为策略输入。"""

    def build_act_request(self, policy_result: dict, robot_obs: dict) -> dict | None
        """从策略输出构建完整 execute 请求（含 actions、blocking）。
        返回 None 表示丢弃本 chunk（如 pipeline 重置待处理）。"""

    def setup_keyboard_handlers(self, kl: KeyboardListener)
        """注册键盘快捷键。默认无操作。"""
```

当前实现（`scripts/run_scheduler.py` 注册）: `openpi`（真机）、`openpi_takeover`（+主臂接管）、`openpi_offline`（数据集回放评测）。phase/prompt 是 checkpoint metadata 声明才激活的可选能力——无 phase 模型下相关键位与 UI 区块不存在，因此同一套调度器覆盖 sm2sm 与 smp2smp 模型。

**启动**:
```bash
python scripts/run_scheduler.py --config configs/scheduler/openpi.yaml
# --policy-url / --robot-url / --master-url 默认取 RB_POLICY_URL / RB_ROBOT_URL /
# RB_MASTER_URL，否则 ws://127.0.0.1:8946 / :9946 / :9948
```

#### Table-1000 批量调度

评测入口创建 `OpenPiBatchScheduler` 并调用 `run_batch()`。调度器连接两个服务，
按 `reset_episode` 返回的行号建立 `OpenPiRow`。每行复用 `OpenPiScheduler` 的
`build_obs_request`、`build_policy_obs`、`build_act_request` 实现。主循环用
`get_obs_batch` 取得有效行，按推理批量上限分组调用 `infer_batch`，再通过
`execute_batch` 下发控制帧。单环境沿用同一路径。

机器人服务负责动作队列，物理推进、判分和专家执行委托给 `table_1000.policy_env`。
开启接管监控后调度器取消推理与执行的重叠，通过 `advance` 和 `episode_result` 获取
每行进展，决定何时发 `expert_takeover` 和 `release`。交还只重建相关行的上下文。
具体字段和时序见[机器人服务接口](../reference/robot-server-api.md#table-1000-批量仿真)。

#### Policy metadata 自动配置

Scheduler 启动时向 Policy Server 发 `get_metadata`，训练期参数（`state_history_size`、`policy_hz`、`image_resolutions` 等）经 `resolve_param` / `resolve_image_format` 解析：**CLI `--overrides` > checkpoint metadata > config yaml**（`scheduler/base.py`）——模型结构参数以训练侧为事实源，yaml 值可能陈旧，与 metadata 冲突时警告并采用 metadata；CLI 覆盖是操作者当下的明确意图（一次性实验），压过 metadata（记 warning）。yaml 只对无 metadata 的来源（老 checkpoint、mock）起作用。**没有兜底默认值**：模型结构参数三处都缺时直接报错——猜一个值等于悄悄用错误形状喂模型。

#### 上下文来源模型

模型输入的每一路上下文，按**来源**分两类：

- **实测**：slave state、图像——来自 robot server 的传感器流，每次观测取最新。
- **last-infer 环路**：`上次推理输出 → proc → 下次推理输入` 的自环。同一机制有两处物化：
  - **robot 侧：master 历史**。proc = 执行队列按时间戳采样——policy chunk 和 teleop 的 `push_action` 都写入同一队列，所以模型看到的 master 历史在自主/遥操间无缝。
  - **scheduler 侧：phase**。proc = 取 chunk 第 `end−latency−1` 步（下次观测时正在执行的那步）。**lock = 冻结 proc**（推理照跑，环路不更新）；手动 override 经 `context_epoch` 使在飞 chunk 失效。

prompt 是第三种：纯手动上下文，无推理反馈。关键性质是**机制与 channel 内容无关**——epoch 失效、丢弃过期 chunk 的逻辑不知道 channel 里装的是 phase 还是别的；将来的记忆类信息走同一环路。phase 只是这个通用环路当前唯一的 scheduler 侧实例（等第二个实例出现再抽象出 Channel 类，见 [conventions.md §6](conventions.md)）。VR 等新接管方式的差异在交互层（不注册手动 override 的键位），环路本身照常。

#### Takeover 与主臂

Takeover 调度器（`openpi_takeover`）连接第三个服务 `--master-url`（`x1pro_master` controller），在 idle / teleop / autonomous 三模式间切换：teleop 时主臂状态经 UDP 转发到从臂，autonomous 时运行策略循环。详见 [Takeover 状态机](takeover-state-machine.md)；遥操链路的设计论证（UDP 选型、时钟/延迟估计）见 [Master Takeover](master-takeover.md)。

#### 控制界面

`scheduler/control.py` 在调度器进程内提供 web UI + JSON WebSocket API（状态、动作、远程 `get_log`），由 `--control-port` 开启（默认 0 = 关闭）。详见 [Scheduler Control UI](../reference/scheduler-control-ui.md)。

---

## 传输层 (`robot_bridge.transport`)

`robot_bridge.transport` 按**通信模式**组织，当前没有公共基类（每种模式只有一个实现，没东西可约束；某模式出现第二个实现时再立接口，见 [conventions.md §6](conventions.md)）：

- **request-response（RPC）**：`websocket.py`（WebSocket + msgpack-numpy）。同步 `call(dict) → dict`，scheduler ↔ policy/robot server 走这条路。换实现靠鸭子类型——任何带 `call`/`close` 的对象都能换进去（gRPC、ZMQ、共享内存等），不需要继承什么。
- **fire-and-forget 消息推送**：`udp.py`。`send(msg)` 无应答，teleop 状态流走这条路。将来 MQTT pub/sub 属于这一类（届时再从两个实现里提炼接口）。
- 将来的媒体流（WebRTC 视频推流）自成一类，传的是视频轨不是消息，与上面两类不共享任何东西。

前两类共享的是 `codec.py` 里的消息契约与编解码。约束只有一条：**必须能传输 dict，且 dict 的值支持以下类型**：

| 类型 | 说明 |
|------|------|
| `np.ndarray` | 任意形状、任意数值 dtype |
| `bytes` | 原始字节（如 JPEG 数据） |
| `str` | UTF-8 |
| `int` / `float` / `bool` | 标量 |
| `None` | |
| `list` / `dict` | 嵌套，递归处理 |

图像可以发送解码后的 `np.ndarray (H,W,3) uint8`，也可以发送 JPEG 压缩的 `bytes`。

> 各服务的具体接口格式（请求/响应字段）见 [Policy Server API](../reference/policy-server-api.md) 和 [Robot Server API](../reference/robot-server-api.md)。

---

## Scheduler 主循环

`SchedulerBase.run_iteration()`（`scheduler/base.py`）每次迭代：

```
1. build_obs_request → get_obs → Robot Server
2. build_policy_obs   — 机器人观测 → 策略输入（状态序列、JPEG 解码）
3. infer → Policy Server                          (~77ms GPU)
4. build_act_request  — 策略输出 → execute 请求（提取、插值）
5. execute → Robot Server（压入执行队列）
```

每步的失败/分支通过返回值驱动外层循环：`"ok"`（正常，计数）、`"skip"`（子类丢弃本 chunk）、`"retry"`（可重试失败，退避 0.1s）、`"stop"`（数据源耗尽，如离线数据集播完）。

**异步流水线（主要模式）**：`execute(blocking=False)` 立即返回；下一次 `get_obs` 带 `wait_condition={"action_queue_remaining": latency_step × factor}`，一次原子调用完成"等到合适时机 + 观测"，避免轮询抖动。推理 + 网络延迟由 `latency_step` 覆盖：观测时队列里（**按观测时基 t0 度量**，见 [robot-server-api](../reference/robot-server-api.md) 的 wait_condition 说明——墙钟度量会被最慢传感流的滞后静默放大有效 latency）还剩 latency_step 个策略步在执行，新 chunk 的前 latency_step 个预测被跳过（它们对应"推理期间已在执行"的时段）。注意墙钟裕量因此是 `latency_step/policy_hz − 观测时基滞后`。

**同步模式是特例**：`latency_step = 0`（或 `execute(blocking=True)`）——队列排空才观测，无流水线重叠，未来 master 状态全部填充（inpainting）。

以 `move_steps=15` 为例：actions `(30, 28)` → 取 master 段 15 步 `(15, 14)` → 插值 factor = control_hz / policy_hz = 100/20 = 5 → `(75, 14)` → Robot Server 以 100Hz 执行（75 帧 ≈ 750ms）。

---

## 关键参数

### 示例模型参数（以 checkpoint metadata 为准）

以下是某个 sm2sm checkpoint 的典型取值，仅作数量级参考；实际值由 Policy Server 的 `get_metadata` 提供，config 只在需要覆盖时填写。

| 参数 | 示例值 | 说明 |
|------|-----|------|
| `mode` | `sm2sm` | slave+master → slave+master |
| `action_horizon` | 30 | 模型一次预测 30 步 |
| `action_dim` | 28 | slave(14) + master(14) |
| `state_history_size` | 3 | 状态序列包含 3 帧历史 |
| `state_future_size` | 2 | 状态序列包含 2 帧未来 |

### 运行时参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `move_steps` | 15 | 每次推理执行多少步预测 |
| `latency_step` | 0 | 流水线延迟补偿（策略步数）；0 = 同步行为 |
| `policy_hz` | 20（来自 metadata） | 策略输出频率 |
| `control_hz` | 100 | Robot Server 执行频率 |
| `debug_iterations` | 0 | 迭代次数（0 = 无限循环） |

插值因子 = `control_hz / policy_hz`（如 100/20=5），自动计算。

### 数据维度参考（sm2sm，move_steps=15）

| 数据 | 形状 | dtype | 说明 |
|------|------|-------|------|
| Image | (H, W, 3) | uint8 | RGB，模型内部缩放到 224x224 |
| slave_state | (14,) | float32 | 当前从臂状态 |
| state（模型输入） | (6, 32) | float32 | 历史序列，填充至 32 维 |
| actions（模型输出） | (30, 28) | float32 | 完整预测序列 |
| master_actions | (15, 14) | float32 | 提取后用于执行 |
| exec_actions | (75, 14) | float32 | 插值后，发送给 Robot Server |

---

## 环境要求

| 组件 | Python 环境 | 关键依赖 |
|------|------------|---------|
| Policy Server | openpi (3.11) | jax[cuda12], openpi |
| Robot Server | sdk_robot (3.12) | x2robot, grpcio |
| Scheduler | robot-bridge (3.12) | numpy, scipy, websockets, msgpack |

Robot Server 不依赖 openpi。Scheduler 不依赖 openpi，参数来自 YAML 配置 + policy metadata。
