# X1 Pro Robot Server 设计文档

> 与代码同步维护的 as-built 文档；批量接口与命令派发核对于 2026-12-25。

本文档描述 `X1ProController` 的当前架构和设计推理。控制器封装 x2robot SDK 的流式接口，提供基于时间戳的观测查询（`get_obs`）、带时间戳的动作执行队列（`execute`）和 UDP 遥操作路径（`push_action`）。

## 代码结构

```
robot_bridge/robot/controllers/x1pro/
├── controller.py       — X1ProController：get_obs / execute / homing / 录制 / UDP
├── stream_worker.py    — 流采集子进程（pose / gripper）
├── exec_worker.py      — 执行子进程（tick + 插值）
├── buffers.py          — TimestampedBuffer（list + bisect）
├── delay_estimator.py  — DelayEstimator（master 时钟 → slave 时钟）
└── helpers.py          — SDK 消息转换（pose ↔ array、JPEG 解码、gripper clip）
```

## 进程模型

三进程架构，目的是绕开 Python GIL：单进程时代 12 个线程（流采集 + 夹爪配对 + 执行）互相抢 GIL，执行 tick 抖动明显。拆分后每个进程各持一条 SDK 连接：

```
┌─ stream_worker 进程 ────────┐      ┌─ 主进程 ────────────────────────────┐
│ SDK 连接 #1                 │      │ SDK 连接 #3（仅图像流）              │
│ 4 线程:                     │  mp  │ stream_consumer 线程 → 状态 buffers │
│   pose_l / pose_r          ─┼─────→│ 3 图像线程 → JPEG bytes 直写本地    │
│   gripper_l / gripper_r    │Queue │   buffers（不走 IPC）               │
└────────────────────────────┘      │ get_obs / execute / recorder /      │
                                    │ _action_queue 管理                  │
┌─ exec_worker 进程 ──────────┐      └───────────────┬────────────────────┘
│ SDK 连接 #2                 │          mp.Queue    │ (ts, action)
│ tick @ control_hz          ←┼──────────────────────┘
│ 前后插值 → set_end_pose     │
└────────────────────────────┘
```

- **stream_worker**：设置 SDK 模式（SDK work mode + END_POSE 控制），跑 4 个状态流线程，数据以 `(stream_name, ts, data)` 元组经 `mp.Queue` 回传主进程。只开最小 7 流集合（4 状态 + 主进程 3 图像）——SDK 在 14 流时会明显降速，joint/head/lift/odom 流已禁用。启动 5 秒后自检各流是否产出数据。
- **exec_worker**：独立 SDK 连接，从 `mp.Queue` 读 `(ts, action)` 插入本地 `TimestampedBuffer`（300 条 ≈ 3s@100Hz），以 `control_hz` tick。每 tick 取 `last_at_or_before(now)` 和 `first_strictly_after(now)` 做线性插值后执行；只有过去数据时跳过（slave 保持上一目标）。这统一了 TCP（自主执行，顺序填充）和 UDP（遥操作，可能丢包留空洞）两条路径——插值天然补洞。附带 tick 间隔监控（单次 > 2× 目标间隔、窗口 p95 > 1.3× 时告警）。
- **主进程**：`stream_consumer` 线程把状态元组写入本地 buffers；3 个图像线程直接消费 SDK 图像流，把 JPEG bytes 写本地 buffer——刻意绕开 IPC，避免大块图像数据阻塞状态队列。

子进程用 `spawn` 启动（各自重新配置 logging），双方就绪事件 30s 超时。

## 核心组件

### TimestampedBuffer（buffers.py）

有界的 `(ts, data)` 缓冲。内部是两个普通 Python list + bisect，而不是 deque：deque 上 bisect 是 O(n) 索引；list 保证真 O(log n)。淘汰是惰性的——长度超过 2× maxlen 才裁剪回 maxlen，查询用 bisect 的 `lo` 参数限制在最后 maxlen 条内，结果与严格有界等价。锁保护，单生产者 + 单消费者安全。

| 方法 | 用途 |
|------|------|
| `append(ts, data)` | 单调递增追加（传感器流） |
| `insert(ts, data)` | bisect 定位插入，容忍乱序（UDP 遥操作） |
| `lookup_nearest(ts)` | 最近邻查询，越界 clamp 到端点不抛错 |
| `last_at_or_before(ts)` / `first_strictly_after(ts)` | exec_worker 插值取前后两点 |
| `first_after(ts)` / `count_after(ts)` | is_idle / wait_condition |
| `latest()` / `latest_ts()` | 队尾 |
| `clear()` | homing 后清空（见下） |

### 动作路径：execute

```python
base = max(now, last_queued_ts)          # 新 chunk 接在队尾，不早于当前
ts_i = base + (i + 1) * dt               # dt = 1 / control_hz
```

每条 action 双写：

1. `_action_queue.insert(ts, a)` — 主进程本地队列，只用于 `get_obs` 的 master_state 历史查询和 `is_idle` / `wait_condition`；
2. `_action_exec_queue.put((ts, a))` — 跨进程队列，exec_worker 消费执行。

`blocking=True` 时以 2ms 轮询 `first_after(now)` 直到队列无未来动作。`wait_condition={"action_queue_remaining": N}` 同样以 2ms 轮询 `count_after(now) <= N`。

### 动作路径：UDP 遥操作

`push_action(master_ts, action)`：master 时间戳经 `DelayEstimator` 转换到 slave 时钟域——

```
exec_ts = master_ts + smoothed_delay + buffer_delay
```

`smoothed_delay` 是 `(slave_recv_ts - master_ts)` 的归一化 EMA（默认 alpha=0.9999，单次 200ms 抖动只挪 0.02ms），一并吸收了时钟偏移和网络延迟，无需 RTT 测量或 NTP。`buffer_delay`（默认 50ms）是 jitter buffer：动作被刻意排到稍晚的未来，给乱序/抖动的包留出重排窗口，由 exec_worker 插值消费。转换后同样双写两个队列。

`on_udp(msg, addr)` 接收 server UDP 监听器解码好的 dict，`cmd` 为 `execute`/`state` 时转 `push_action`。

### get_obs

时间基准（与旧版一致，已核对现行代码）：

- `latest_ts` = 所有**被请求的** buffer 的最新时间戳的 min（pose 永远参与；请求 state/image 时纳入 gripper；请求 image 时再纳入三路图像）。buffer 未填充时最多等 10s。
- `slave_state_ts` / `image_ts`：相对 `latest_ts` 的偏移，逐点 `lookup_nearest` 拼出 `(N, 14)` / 图像序列。
- `master_state_ts`：相对 `min(latest_ts, queue_end)` 的偏移，查 `_action_queue`。异步模式下 `queue_end > latest_ts`，master 与传感器共享 `latest_ts` 基准，对齐训练时同刻采样；同步模式下传感器持续前进而队列冻结在 `queue_end`，以 `queue_end` 为基准避免多个历史查询被 clamp 成同一个队尾动作——存在小的时间基差，但比静默复制队尾动作（更严重的训练分布违背）好。队列为空时逐点 fallback 到实测 slave pose。
- 图像：buffer 里存 JPEG bytes，先解码为 RGB ndarray，再交给 `robot_bridge/utils/image.py` 的 `process_images` 按 `image_format` 处理——支持全局或按相机指定 `size`、`encoding: jpeg` + `quality`（重新编码为 `list[bytes]`，网络传输省流）。
- 响应附带诊断字段：`obs_lag_ms`（now − latest_ts）和 `stream_lags`（各流滞后 ms）；滞后 > 100ms 打 warning 并点名最慢流。

### 夹爪时间戳

夹爪流（`get_position_stream`）没有 SDK 时间戳，直接在 stream_worker 到达时取 `time.time()`（stream_worker.py `_gripper_stream_worker`）。旧版曾用 `GripperTimestampMatcher`（三线程 FIFO 配对 pose 流的 SDK 时间戳，左右共 6 线程）；已删除——配对复杂度和 6 个额外线程的 GIL 开销，换来的精度提升可忽略（pose SDK 时间戳与 wall clock 偏差仅 ~5ms 量级，且 gripper 本身低带宽）。

### homing

开夹爪 → 等待 → 双臂线性插值回零位 → 合夹爪，整段生成为 action 序列 `execute(blocking=True)`。完成后 `_action_queue.clear()`：homing 语义上是任务复位，清掉指令历史后 master_state 查询 fallback 到实测 slave pose，等价于刚开机的状态；不清的话队尾（回零指令 + 夹爪开合斜坡）会作为分布外的 master 上下文喂给策略。

### 录制

`start_recording` 在容器 `ex001-recorder-1` 内 `docker exec … ros2 bag record`，录固定 topic 列表（双臂 end_pose / joint_states、夹爪、head/lift/odom、三路压缩图像、控制器指令），输出到容器内的挂载目录，例如 `/mnt/recordings/<episode>`。`stop_recording` 需第二个 `docker exec` 向容器内进程发 SIGINT（`docker exec` 不转发信号），让 `ros2 bag record` 优雅落盘 metadata.yaml；落盘后第三个 `docker exec` 把 episode 目录打成 `<episode>.tar`（先写 `.tar.partial` 再 rename，成功后 `rm -rf` 原目录），失败只记日志、保留目录——录到的数据比打包重要。

## Server 层（robot/server.py）

`create_robot_server` 构建 `DualServer` = WebSocket 服务 + 可选 UDP 监听：

- WebSocket 服务仅内置 `get_log`。其余命令只派发到 controller 的 `handle_{cmd}(request)`。`get_obs`、`execute` 等通用命令由基类的 `handle_` 方法包装，缺少处理方法时返回未知命令错误。
- **UDP 监听按需开启**：基类定义了 `on_udp`（抛 NotImplementedError），所以不能用 hasattr 判断——只有 controller **类**真正覆写了 `on_udp` 才绑定 `udp_port`。这是防呆：不能处理 UDP 包的 server（如 master server）不该占着端口对每个包抛异常。X1ProController 覆写了，slave 侧 UDP 遥操作路径由此接通。（scheduler 自己的 master 状态监听用临时端口，经 `start_state_push` 告知 master，与各 server 的 TCP+1 无关。）

## 配置参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `sdk_url` | `x2://x1pro.example.org:50051` | 三条 SDK 连接共用 |
| `state_buffer_size` | 1000 | pose/gripper buffer（~4s @250Hz） |
| `image_buffer_size` | 120 | 图像 buffer（~4s @30Hz） |
| `action_buffer_size` | 2000 | 主进程动作队列（20s @100Hz 历史） |
| `buffer_delay_ms` | 50 | UDP 遥操作 jitter buffer |
| `delay_ema_alpha` | 0.9999 | DelayEstimator EMA |
| `recorder.output_dir` | 见部署配置 | 容器内挂载目录的绝对路径，例如 `/mnt/recordings` |

## 时钟系统

| 数据源 | 时间戳来源 | 频率 |
|--------|-----------|------|
| pose (l/r) | SDK `header.stamp` | ~250Hz |
| gripper (l/r) | 到达时 `time.time()` | ~250Hz |
| image (face/l/r) | SDK `header.stamp` | ~30Hz |
| action queue (TCP) | `time.time()` | control_hz |
| action queue (UDP) | master_ts 经 DelayEstimator 转换 | master 推送频率 |

SDK 时间戳与 wall clock 有 ~5ms 量级偏移；`lookup_nearest` 的 clamp 行为保证偏移不导致查询失败。

## 历史验证记录（多进程重构前）

> 以下结论来自单进程版本的 e2e 验证（`scripts/tests/x1pro/x1pro_server_sync.py` / `x1pro_server_async.py`，100Hz control、20Hz policy、100 步 chunk、200ms 模拟推理），具体耗时数字已随多进程重构失效，仅保留定性结论：

1. get_obs 的 slave_state / master_state / images 形状、取值、时间戳对齐正确；master_state 支持历史与未来查询，队列空时 fallback 正确。
2. 异步模式（`wait_condition={"action_queue_remaining": 40}`）下新 chunk 无缝续接队尾，机器人运动无中断；同步模式 chunk 间有预期停顿。
3. 不传 `image_ts` 可显著降低单次请求网络开销。
