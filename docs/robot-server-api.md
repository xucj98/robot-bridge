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
{"cmd": "get_obs"}
```

**响应**：

```python
{
    "status": "ok",
    "obs": {
        "images": {<name>: np.ndarray, ...},
        <其他字段>: ...,
    }
}
```

> 离线数据集控制器会在 `obs` 中额外返回 `"offline_dataset_status"` 字段，见下方 X2Robot Offline 章节。

### `execute` — 执行动作序列

**请求**：

```python
{
    "cmd": "execute",
    "actions": {<name>: np.ndarray, ...},  # 各数组长度相同 (N, ...)
    "blocking": True,                      # 可选，默认 True
}
```

- `actions` 必须是 dict，值为命名数组序列
- 所有数组第 0 维长度必须相同（N）
- `blocking=True`：等待执行完所有 N 步后返回
- `blocking=False`：入队后立即返回

**响应（blocking=True）**：

```python
{"status": "ok", "executed": N}
```

**响应（blocking=False）**：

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
{"status": "ok", "idle": bool, "step": int, "total": int}
```

### 错误响应

```python
{"status": "error", "message": str}
```

> 观测和动作的具体字段取决于控制器实例，见下方各 controller 定义。

---

## Controller 实例

### Mock

用于本地测试，不连接真实机器人。根据配置的 schema 校验输入，观测返回零填充数据。

**`get_obs` 响应**：

```python
{
    "status": "ok",
    "obs": {
        "images": {
            "face_view":        np.ndarray,  # (224, 224, 3) uint8, RGB
            "left_wrist_view":  np.ndarray,  # (224, 224, 3) uint8, RGB
            "right_wrist_view": np.ndarray,  # (224, 224, 3) uint8, RGB
        },
        "slave_state": np.ndarray,  # (14,) float32
        "grippers":    np.ndarray,  # (2,) float32
    }
}
```

**`execute` 请求**：

```python
{
    "cmd": "execute",
    "actions": {"arms": np.ndarray},  # (N, 14) float32
    "blocking": True,
}
```

### X2Robot（真实机器人）

连接 X1 Pro 双臂机器人，采集真实传感器数据并在 200Hz 下执行动作。

**`get_obs` 响应**：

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

**`execute` 请求**：

```python
{
    "cmd": "execute",
    "actions": {"arms": np.ndarray},  # (N, 14) float32，绝对末端位姿
    "blocking": True,
}
```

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

**`execute` 请求**：同 X2Robot。
