# 架构设计

## 概述

本系统使用**三服务架构**将训练好的 VLA 策略（如 Pi0）部署到物理机器人上：Policy Server、Robot Server、Scheduler。三者通过共享的传输层（`robot_bridge.transport`）通信。

```
┌──────────────────────┐       ┌─────────────┐        ┌──────────────────────┐
│   Policy Server      │       │  Scheduler  │        │   Robot Server       │
│   (云端 / GPU)        │       │  (边缘)     │        │   (机器人 / 设备)      │
│                      │       │             │        │                      │
│  robot_bridge.       │       │ robot_bridge│        │  robot_bridge.       │
│  policy.server       │       │ .scheduler  │        │  robot.server        │
│                      │       │             │        │                      │
│  ├─ 直接加载模型       │◄──────┤             ├───────►│  ├─ x2robot SDK      │
│  ├─ Pi0 推理          │ infer │  业务逻辑:   │  obs   │  ├─ 传感器采集         │
│  ├─ WebSocket Server │       │  state seq  │        │  │   - 3 相机         │
│  │   port 8000       │──────►│  master_q   │◄───────│  │   - 双臂位姿       │
│  │                   │ action│  interp     │ execute│  │   - 夹爪          │
│  └─ PolicyBackend    │       │             │        │  ├─ 200Hz 控制循环    │
│                      │       │             │        │  │   - set_end_pose  │
│                      │       │             │        │  │   - set_gripper   │
│                      │       │             │        │  └─ ActionExecutor   │
└──────────────────────┘       └─────────────┘        └──────────────────────┘
         ▼                                                       ▼
         └────────── robot_bridge.transport ──────────────────────┘
```

## 设计原则

1. **高频控制留在本地** — Robot Server 内部以 200Hz 执行 `set_end_pose`，避免 WiFi 抖动。
2. **网络只传观测和动作序列** — 图像和状态走网络，高频控制命令不走。
3. **业务逻辑在 Scheduler** — Robot Server 和 Policy Server 是无业务逻辑的薄服务。
4. **对称传输层** — scheduler↔policy 和 scheduler↔robot 使用同一 `robot_bridge.transport` 层。
5. **可插拔后端** — Policy backend（openpi 等）和 robot controller（真实、mock、数据集回放）可互换。

---

## 组件设计

### 1. Policy Server (`robot_bridge.policy.server`)

**运行环境**: openpi (Python 3.11, JAX + CUDA)

**职责**:
- 直接加载 Pi0 模型 checkpoint（不需要 openpi 的 `serve_policy.py`）
- 接收 obs dict，调用 `policy.infer(obs)`，返回 actions
- 无状态 — 不含业务逻辑

**Backend 接口**:
```python
class PolicyBackend:
    def infer(self, obs: dict) -> dict:
        """输入: {images, state, prompt} → 输出: {actions}"""
```

当前实现: `OpenPiBackend` — 在进程内加载 openpi checkpoint。

**启动**:
```bash
python scripts/run_policy_server.py \
    --config configs/policy_backends/openpi.yaml \
    --port 8000 \
    --overrides \
        params.policy_config=config-name \
        params.policy_dir=/path/to/checkpoint/
```

### 2. Robot Server (`robot_bridge.robot.server`)

**运行环境**: sdk_robot (Python 3.12, x2robot SDK)

**职责**:
- 连接 x2robot SDK (`x2://<x2robot-sdk-ip>:50051`)
- 设置 SDK 模式 + END_POSE 控制模式
- 响应 `get_obs`: 采集 3 相机图像 + 双臂末端位姿 + 夹爪位置
- 响应 `execute`: 接收动作序列，在后台线程以 200Hz 执行
- 维护 `ActionExecutor` 守护线程，避免阻塞观测采集

**Controller 接口**:
```python
class RobotControllerBase:
    def get_obs(self) -> dict
    def execute_one_step(self, action: np.ndarray)
    def homing(self)
```

当前实现: `X1ProController`（真实机器人）, `MockRobotController`（本地测试）。

**启动**:
```bash
# 真实机器人
python scripts/run_robot_server.py \
    --config configs/robot_controllers/x2robot.yaml \
    --port 9000 \
    --overrides \
        params.sdk_url=x2://<x2robot-sdk-ip>:50051

# Mock 模式（无物理机器人）
python scripts/run_robot_server.py \
    --config configs/robot_controllers/mock.yaml \
    --port 9000
```

### 3. Scheduler (`robot_bridge.scheduler`)

**运行环境**: robot-bridge (Python 3.12, numpy/scipy/websockets/msgpack，不需要 openpi, x2robot sdk)

**职责**:
- 通过 `robot_bridge.transport` 连接 Policy Server 和 Robot Server
- 运行同步主循环: `get_obs → build_state → infer → process_actions → execute → 等待执行完成 → 重复`
- 状态序列构建（history + current + future）
- master_queue 管理（sm2sm 模式下的虚拟领航者）
- `move_steps` / `latency_step` 控制
- 动作插值（control_hz / policy_hz）

所有参数通过 YAML 配置传入，运行时不依赖 openpi。

**子类接口**:
```python
class SchedulerBase:
    def init_state(self)
        """传输连接建立后调用，初始化内部状态。"""

    def build_policy_obs(self, robot_obs: dict) -> dict
        """将机器人观测转换为策略输入。"""

    def process_actions(self, policy_result: dict, robot_obs: dict) -> np.ndarray
        """从策略输出提取可执行动作。"""
```

当前实现: `OpenPiSm2SmSyncScheduler` — openpi sm2sm 同步模式调度器。

**启动**:
```bash
python scripts/run_scheduler.py \
    --config configs/scheduler/openpi_sm2sm_sync.yaml \
    --policy-url ws://<policy-ip>:8000 \
    --robot-url ws://<robot-ip>:9000
```

---

## 传输层 (`robot_bridge.transport`)

`robot_bridge.transport` 按**通信模式**组织，没有公共基类：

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

> 各服务的具体接口格式（请求/响应字段）见 [Policy Server API](policy-server-api.md) 和 [Robot Server API](robot-server-api.md)。

---

## Scheduler 主循环

```
每次迭代（同步，无固定频率）:

1. get_obs → Robot Server          (~20-50ms)
2. 构建状态序列                     (<1ms)
   - slave_history + master_queue → (seq_len, 32) state
3. infer → Policy Server           (~77ms GPU)
4. 提取 master 动作                (<1ms)
   - actions[:, 14:28] → (30, 14)
   - 跳过 latency_step=2，取 move_steps=15 → (15, 14)
5. 更新 master_queue               (<1ms)
6. 插值                            (<1ms)
   - (15, 14) → interpolate(factor=10) → (151, 14)
7. execute → Robot Server（阻塞）   (~5ms 网络 + 执行时间)
   - Robot Server 后台 200Hz 执行（151 帧 ≈ 755ms）
8. 等待执行完成，回到步骤 1
```

---

## 关键参数

### 模型参数 (pick_sm2sm)

| 参数 | 值 | 说明 |
|------|-----|------|
| `policy_mode` | `sm2sm` | slave+master → slave+master |
| `action_horizon` | 30 | 模型一次预测 30 步 |
| `action_dim` | 28 | slave(14) + master(14) |
| `state_history_size` | 3 | 状态序列包含 3 帧历史 |
| `state_future_size` | 2 | 状态序列包含 2 帧未来 |
| `only_right_obs` | True | 只观测右臂（左臂用均值遮蔽，由 openpi ArxInputs transform 处理） |

### 运行时参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `move_steps` | 15 | 每次推理执行多少步预测 |
| `latency_step` | = state_future_size | 跳过前 N 步预测（延迟补偿） |
| `policy_hz` | 20 | 策略输出频率 |
| `control_hz` | 200 | Robot Server 执行频率 |
| `debug_iterations` | 0 | 迭代次数（0 = 无限循环） |

插值因子 = `control_hz / policy_hz`（如 200/20=10），自动计算。

### 数据维度参考

| 数据 | 形状 | dtype | 说明 |
|------|------|-------|------|
| Image | (H, W, 3) | uint8 | RGB，模型内部缩放到 224x224 |
| slave_state | (14,) | float32 | 当前从臂状态 |
| state（模型输入） | (6, 32) | float32 | 历史序列，填充至 32 维 |
| actions（模型输出） | (30, 28) | float32 | 完整预测序列 |
| master_actions | (15, 14) | float32 | 提取后用于执行 |
| exec_actions | (151, 14) | float32 | 插值后，发送给 Robot Server |

---

## 环境要求

| 组件 | Python 环境 | 关键依赖 |
|------|------------|---------|
| Policy Server | openpi (3.11) | jax[cuda12], openpi |
| Robot Server | sdk_robot (3.12) | x2robot, grpcio |
| Scheduler | robot-bridge (3.12) | numpy, scipy, websockets, msgpack |

Robot Server 不依赖 openpi。Scheduler 不依赖 openpi，所有参数从 YAML 配置传入。
