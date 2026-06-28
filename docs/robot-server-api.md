# Robot Server 接口文档

## 概述

Robot Server 运行在机器人设备上，提供观测采集和动作执行服务。客户端通过 WebSocket 发送命令 dict，服务端返回结果 dict。

- **地址**：`ws://<host>:<port>`（默认 `ws://0.0.0.0:9000`）
- **协议**：WebSocket，同步请求-响应
- **序列化**：msgpack，支持 numpy ndarray、bytes、str、int/float/bool、None、list、dict

## 通用接口

所有请求都带 `"cmd"` 字段，共有三个命令。所有响应都带 `"status"` 字段（`"ok"` / `"error"`）。

### `get_obs` — 获取观测

**请求**：

```python
{
    "cmd": "get_obs",
    "slave_state_ts": [offset, ...],    # 可选，时间戳偏移列表（秒）
    "master_state_ts": [offset, ...],   # 可选，时间戳偏移列表（秒）
    "image_ts": [offset, ...],          # 可选，时间戳偏移列表（秒）
    "wait_condition": {"action_queue_remaining": N},  # 可选，等待条件
}
```

所有 `*_ts` 参数都是**时间戳偏移列表**，相对于服务端所有相关 buffer 的最新公共时间戳（`latest_ts`）。偏移为负表示过去，为正表示未来。

- 如果某个 `*_ts` 参数省略（`None`），则响应中**不包含**对应字段。
- 如果提供了 `*_ts`，则返回对应字段，形状为 `(len(ts), ...)`。

**`wait_condition`**（可选）：如果提供，服务端在返回观测前阻塞等待条件满足。当前支持：

| 条件 | 含义 |
|------|------|
| `{"action_queue_remaining": N}` | 等待动作队列中剩余（`ts > now`）的 action 数 ≤ N 时返回 |

此机制使 scheduler 可以用单次原子请求完成"等待执行时机 + 获取观测"，避免分开轮询的时钟抖动。

**响应**：

```python
{
    "status": "ok",
    "obs": {
        "slave_state": np.ndarray,    # (len(slave_state_ts), 14) float32，仅当请求时返回
        "master_state": np.ndarray,   # (len(master_state_ts), 14) float32，仅当请求时返回
        "images": {                    # 仅当请求时返回
            "face_view": np.ndarray,        # (len(image_ts), H, W, 3) uint8 RGB
            "left_wrist_view": np.ndarray,
            "right_wrist_view": np.ndarray,
        },
    }
}
```

### `execute` — 推入动作序列

**请求**：

```python
{
    "cmd": "execute",
    "actions": {"arms": np.ndarray},  # (N, 14) float32
    "blocking": False,                 # 可选，默认 False
}
```

- `actions` 必须是 dict，值为命名数组序列
- 所有数组第 0 维长度必须相同（N）
- `blocking=False`（默认）：为每个 action step 分配时间戳（从当前时间起，间隔 `1/control_hz`），推入内部动作队列后立即返回
- `blocking=True`：推入队列后阻塞等待，直到所有 queued action 执行完毕再返回
- 如果队列中仍有未执行的 action，新 chunk 的时间戳从最后一个已排队 action 之后开始，保证连续

**响应**：

```python
{"status": "ok", "queued": N}
```

### `is_idle` — 查询执行状态

**请求**：

```python
{"cmd": "is_idle"}
```

**响应**：

```python
{"status": "ok", "idle": bool}
```

`idle=True` 表示动作队列中没有未来（`ts > now`）的 action。

### 错误响应

```python
{"status": "error", "message": str}
```

---

## Controller 实例

### X1 Pro

连接 X1 Pro 双臂机器人，通过 x2robot SDK 流式接口采集传感器数据，在 `control_hz` 下执行动作。

**配置**（`configs/robot_controllers/x1pro.yaml`）：

```yaml
controller: x1pro
params:
  sdk_url: x2://192.168.31.174:50051
  control_hz: 100.0
```

**`get_obs` 请求示例**：

```python
{
    "cmd": "get_obs",
    "slave_state_ts": [-0.1, -0.08, -0.06, -0.04, -0.02, 0.0],
    "master_state_ts": [-0.1, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04],
    "image_ts": [0.0],
}
```

**`get_obs` 响应示例**：

```python
{
    "status": "ok",
    "obs": {
        "slave_state": np.ndarray,    # (6, 14) float32
        "master_state": np.ndarray,   # (8, 14) float32
        "images": {
            "face_view": np.ndarray,        # (1, H, W, 3) uint8 RGB
            "left_wrist_view": np.ndarray,
            "right_wrist_view": np.ndarray,
        },
    }
}
```

**数据格式**：

| 字段 | 形状 | dtype | 说明 |
|------|------|-------|------|
| `slave_state` | (N, 14) | float32 | `[left_pose(6), left_gripper(1), right_pose(6), right_gripper(1)]` |
| `master_state` | (N, 14) | float32 | 同上格式，从动作队列按时间戳查询 |
| `images.face_view` | (N, H, W, 3) | uint8 | 头部相机 RGB |
| `images.left_wrist_view` | (N, H, W, 3) | uint8 | 左腕相机 RGB |
| `images.right_wrist_view` | (N, H, W, 3) | uint8 | 右腕相机 RGB |

- pose 6 维：`[x, y, z, roll, pitch, yaw]`
- `master_state` 的时间戳偏移可以为正（未来），查的是动作队列中已排队但尚未执行的 action
- `master_state` 查询时如果动作队列为空，返回当前 slave_state 作为 fallback

**`execute` 请求**：

```python
{
    "cmd": "execute",
    "actions": {"arms": np.ndarray},  # (N, 14) float32，绝对末端位姿 + 夹爪
}
```

每个 action step 的 14 维格式同 `slave_state`：`[left_pose(6), left_gripper(1), right_pose(6), right_gripper(1)]`。

> X1 Pro 的具体代码设计和验证结果见 [x1pro-server-design.md](x1pro-server-design.md)。

### X2Robot Offline（数据集回放）

回放录制的数据集用于离线评估。`get_obs` 逐帧返回录制数据，`execute` 记录预测动作用于生成对比图。

`obs` 中额外包含 `"offline_dataset_status"` 字段，取值：

| 值 | 含义 |
|---|---|
| `"running"` | 正常帧 |
| `"ep_init"` | 新 episode 的第一帧（scheduler 应调用 `init_state()` 重置内部状态） |
| `"dataset_done"` | 所有 episode 已耗尽（scheduler 应停止循环） |

**`get_obs` 响应**：

```python
{
    "status": "ok",
    "obs": {
        "images": {<name>: np.ndarray, ...},
        "slave_state": np.ndarray,  # (14,) float32
        "grippers":    np.ndarray,  # (2,) float32
        "offline_dataset_status": str,  # "running" / "ep_init" / "dataset_done"
    }
}
```

> 当 `offline_dataset_status` 为 `"dataset_done"` 时，`obs` 中除该字段外无其他数据。

**`execute` 请求**：同 X1 Pro。
