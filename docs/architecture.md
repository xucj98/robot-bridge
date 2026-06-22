# 架构设计

## 概述

本系统使用**三服务架构**将训练好的 VLA 策略（如 Pi0）部署到物理机器人上：Policy Server、Robot Server、Scheduler。三者通过共享的传输层（WebSocket + msgpack-numpy）通信。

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
         └────────── robot_bridge.transport (WebSocket) ────────┘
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

当前实现: `X2RobotController`（真实机器人）, `MockRobotController`（本地测试）。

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

**运行环境**: 任意（只需 numpy/scipy/websockets/msgpack，不需要 openpi, x2robot sdk）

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

## 接口规范

### 传输层 (`robot_bridge.transport`)

所有消息都是普通 `dict`。支持的值类型：

| 类型 | 支持 | 说明 |
|------|------|------|
| `np.ndarray` | ✅ | 编码为 `{__ndarray__, data, dtype, shape}` |
| `bytes` | ✅ | 原始字节（如 JPEG 数据） |
| `str` | ✅ | |
| `int` / `float` / `bool` | ✅ | |
| `None` | ✅ | |
| `list` / `dict`（嵌套） | ✅ | 递归处理 |

图像数据可以发送解码后的 `np.ndarray (H,W,3) uint8`，也可以发送 JPEG 压缩的 `bytes`，两者都完全支持。

### 接口 A: Scheduler ↔ Robot Server

请求-响应协议。每个请求是一个带 `cmd` 字段的 dict。

#### A.1 `get_obs` — 获取观测

**请求**:
```python
{"cmd": "get_obs"}
```

**响应**:
```python
{
    "status": "ok",
    "obs": {
        "images": {
            "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
            "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
            "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
        },
        "slave_state": np.ndarray,  # (14,) float32
        "grippers":    np.ndarray,  # (2,) float32
    }
}
```

**`slave_state` 14 维布局**:
```
索引   含义
0-2    左臂末端位置 [x, y, z]（米）
3-5    左臂末端姿态 [roll, pitch, yaw]（弧度，xyz 欧拉角）
6      左夹爪位置 (0.0 ~ 4.5)
7-9    右臂末端位置 [x, y, z]
10-12  右臂末端姿态 [roll, pitch, yaw]
13     右夹爪位置
```

#### A.2 `execute` — 执行动作序列

**请求**:
```python
{
    "cmd": "execute",
    "actions": np.ndarray,  # (N, 14) float32
    "blocking": True,       # 默认 True，阻塞等待执行完成
}
```

**`actions` 14 维布局**（同 `slave_state`）:
```
每行: [left_x, left_y, left_z, left_r, left_p, left_y, left_gripper,
       right_x, right_y, right_z, right_r, right_p, right_y, right_gripper]
```

这些是**绝对末端位姿**，直接传给 `set_end_pose`。欧拉角（xyz 序）在 Robot Server 内部转换为四元数。

**响应**（blocking=True，默认）:
```python
{"status": "ok", "executed": N}
```

**响应**（blocking=False）:
```python
{"status": "ok", "queued": N}
```

#### A.3 `is_idle` — 查询执行状态

**响应**:
```python
{"status": "ok", "idle": bool, "step": int, "total": int}
```

### 接口 B: Scheduler ↔ Policy Server

同一传输层，同一协议。

**请求**（obs dict）:
```python
{
    "images": {
        "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
        "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
        "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
    },
    "prompt": str,
    "state": np.ndarray,    # (seq_len, 32) float32
}
```

**响应**:
```python
{
    "actions": np.ndarray,       # (action_horizon, action_dim) = (30, 28)
}
```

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
| Scheduler | 任意 | numpy, scipy, websockets, msgpack |

Robot Server 不依赖 openpi。Scheduler 不依赖 openpi，所有参数从 YAML 配置传入。
