# 图像传输优化：resize + JPEG 编码

> Bench 快照：测于 2026-06 下旬。编码设计（`utils/image.py`）沿用至今；
> 文中 `controllers/x1pro.py` 现为 `x1pro/` 包。背景表与结果表来自两次
> 不同的测量（340ms vs 290ms 基线），以结果表为准。

## 背景

`get_obs` 请求返回 3 路相机图像（face_view 1280×720, left/right_wrist_view 640×480）,
原始格式为 `(N, H, W, 3) uint8` ndarray, 通过 WebSocket (msgpack + `tobytes()`) 传输。

基准测试显示, 图像传输是推理循环的主要瓶颈:

| 模式 | mean | median |
|------|------|--------|
| 无图像 | 11.53 ms | 11.69 ms |
| raw, 原始分辨率 | 340.19 ms | 338.49 ms |

图像传输占整个 `get_obs` 往返的 ~97%, 而策略模型只需要 224×224 输入
（OpenPI 内部 `ResizeImages(224, 224)` 会在推理时做缩放）。

## 设计决策

### 编码 vs 缩放：两个独立的优化

- **Resize（缩放）**: 改变图像内容, 属于业务逻辑, 由 controller/scheduler 决定
- **JPEG 编码**: 数据序列化方式, 但不属于 transport 层

### 为什么 JPEG 编码不放 transport 层

Transport 层的职责是"把 dict 可靠地传到对面"。它不知道哪些 ndarray 是图像、
哪些是状态数据。如果让 transport 自动判断, 需要靠形状猜测（3 维 + uint8 + 末维 3）,
或者要求调用方传 metadata 标记字段类型——这会让 transport 理解业务语义, 违反职责分离。

因此 JPEG 编码放在 `robot_bridge/utils/image.py`, 由 controller 显式调用。
Transport 层只看到 `bytes`, 不关心内容是什么。

### Transport 层 `call` 接口的适用性

`call(request) -> response` 天然绑定可靠同步语义。如果未来需要"容忍丢包"的
远程遥操场景, 应新增一个 UDP transport, 而非修改现有接口。
（后来确实这么做了：`transport/udp.py` 的消息级 fire-and-forget 一对,
用于 takeover 的 teleop 状态流。）当前 WebSocket + TCP 在 RPC 路径上仍是最优。

## 实现

### 接口设计

`get_obs` request 增加可选的 `image_format` 参数:

```python
{
    "cmd": "get_obs",
    "image_ts": [0.0],
    "image_format": {
        "size": [224, 224],      # [H, W], 可选, None=原始尺寸;
                                 # 也支持逐相机 dict: {"face_view": [H, W], ...}
        "encoding": "jpeg",      # "jpeg" | "raw"(默认)
        "quality": 90,           # JPEG quality, 默认 90
    }
}
```

- `image_format=None`（默认）: 返回 `np.ndarray (N, H, W, 3) uint8` — 行为不变
- `image_format={"encoding": "jpeg"}`: 返回 `list[bytes]` — JPEG 编码
- `image_format={"size": [224, 224]}`: resize 后返回 — ndarray 或 JPEG

Scheduler 侧 `build_policy_obs` 自动检测: `bytes` → `decode_jpeg`, `ndarray` → 直接用。

### 新增文件

| 文件 | 说明 |
|------|------|
| `robot_bridge/utils/__init__.py` | 空 |
| `robot_bridge/utils/image.py` | `encode_jpeg`, `decode_jpeg`, `process_images` |

### 修改文件

| 文件 | 改动 |
|------|------|
| `controllers/base.py` | `get_obs` 增加 `image_format` 参数 + docstring |
| `controllers/x1pro/`（时为单文件 x1pro.py） | `get_obs` 支持 resize + JPEG 编码 |
| `controllers/mock.py` | 同上 |
| `controllers/x2robot_offline.py` | 同上 |
| `robot/server.py` | 透传 `image_format` |
| `scheduler/base.py` | docstring 更新 |
| `scheduler/openpi_sm2sm_sync.py` | `build_obs_request` 带 `image_format`, `build_policy_obs` 自动解码 |
| `scheduler/openpi_sm2sm_async.py` | 同上 |
| `configs/scheduler/openpi_sm2sm_sync.yaml` | 增加 `image_format` |
| `configs/scheduler/openpi_sm2sm_async.yaml` | 同上 |

## 实验结果

测试环境: 本地 → X1 Pro 机器人 (`xr@x1pro.example.org:9946`), 50 次迭代, 5 次 warmup。

```
python scripts/bench/image_transport/bench_get_obs.py --robot-url ws://x1pro.example.org:9946 --iterations 50
```

| 模式 | mean (ms) | median (ms) | stdev (ms) | max (ms) | vs raw native |
|------|-----------|-------------|------------|----------|---------------|
| no image | 12.03 | 10.92 | 5.86 | 35.14 | — |
| raw, native res (1280×720 + 640×480) | 290.01 | 288.21 | 45.67 | 405.17 | 1.0x (基准) |
| jpeg, native res | 41.74 | 40.45 | 11.59 | 92.57 | 6.9x |
| raw, 224×224 | 57.69 | 51.74 | 21.54 | 135.19 | 5.0x |
| **jpeg, 224×224** | **32.95** | **30.51** | **11.42** | **77.78** | **8.8x** |

### 分析

- **Resize 贡献**: raw native → raw 224 = 290→58ms (5.0x), 数据量从 ~2.8MB 降到 ~0.45MB
- **JPEG 贡献**: raw native → jpeg native = 290→42ms (6.9x), raw 224 → jpeg 224 = 58→33ms (1.7x)
- **两者叠加**: jpeg 224×224 最优, 仅比无图像基线多 ~21ms

### 原始分辨率数据量

| 相机 | 分辨率 | 单帧大小 |
|------|--------|---------|
| face_view | 1280×720×3 | 2.76 MB |
| left_wrist_view | 640×480×3 | 0.92 MB |
| right_wrist_view | 640×480×3 | 0.92 MB |
| **合计** | | **4.60 MB** |

224×224 JPEG 后三路合计约 15-30 KB, 压缩比 ~150-300x。
