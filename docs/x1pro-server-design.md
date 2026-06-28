# X1 Pro Robot Server 设计文档

本文档描述 `X1ProController` 的代码设计、关键决策和验证结果。

## 概述

`X1ProController` 封装了 x2robot SDK 的流式接口，提供基于时间戳的观测查询和带时间戳的动作执行队列。核心设计目标：

1. **统一时间戳查询** — 所有传感器数据（pose、gripper、image）和动作队列都通过时间戳查询，支持历史和未来
2. **非阻塞执行** — `execute` 推入队列后立即返回，后台线程按时间戳执行
3. **原子等待** — `get_obs` 支持 `wait_condition`，单次请求完成"等待 + 查询"

## 代码结构

```
robot_bridge/robot/controllers/x1pro.py
├── TimestampedBuffer          — 带时间戳的 bounded deque + bisect 查询
├── GripperTimestampMatcher    — 夹爪时间戳配对（三线程 FIFO）
└── X1ProController            — 主控制器
    ├── 流式数据采集              — 7 个后台线程 + 3 个夹爪配对线程
    ├── 动作队列 + 执行线程        — deque + bisect 调度
    └── get_obs / execute / is_idle
```

## 核心组件

### TimestampedBuffer

带时间戳的 bounded deque，线程安全（单生产者 + 单消费者）。

```python
class TimestampedBuffer:
    def append(ts: float, data: Any)
    def latest_ts() -> Optional[float]
    def latest() -> Optional[Tuple[float, Any]]
    def lookup_nearest(ts: float) -> Tuple[float, Any]    # 越界返回端点值
    def first_after(ts: float) -> Optional[Tuple[float, Any]]  # 执行线程用
    def count_after(ts: float) -> int                     # wait_condition 用
```

- 内部用 `collections.deque(maxlen=N)`，满了自动淘汰最旧条目
- `lookup_nearest` 用 bisect 查找最接近的时间戳，越界时 clamp 到端点（不抛异常）
- `first_after` / `count_after` 用于执行线程和 `wait_condition`

> 命名说明：虽然类名曾叫 `TimestampedRingBuffer`，但实际是 deque 实现，不是真正的 ring buffer（数组 + 取模索引）。deque + bisect 的方案更简单，且 bisect 需要逻辑连续有序的数据。

### GripperTimestampMatcher

夹爪数据（`JointState`）没有 SDK 时间戳，通过三线程 FIFO 方案配对 pose stream 的 SDK 时间戳：

```
pose_ts_thread  ──→  pose_ts_queue  ──┐
                                      ├──→ matcher_thread ──→ output_buffer
gripper_thread  ──→  gripper_queue  ──┘
```

- **pose_ts_thread**: 消费 `get_end_pose_stream()`，提取 SDK 时间戳推入队列
- **gripper_thread**: 消费 `get_position_stream()`，推入夹爪位置
- **matcher_thread**: 两个队列都非空时各 pop 一个，配对成 `(ts, gripper_pos)` 写入 output buffer

左右各一组，共 6 个线程。加上 2 个 pose stream + 3 个 image stream + 1 个执行线程 = 12 个后台线程。

### 动作队列 + 执行线程

动作队列是一个 `TimestampedBuffer`，存储 `(ts, action)` 对。

**`execute(actions)`**：

```python
arms = np.asarray(actions["arms"], dtype=np.float32)  # (N, 14)
now = time.time()
last = self._action_queue.latest()
base = max(now, last[0] + self._dt) if last else now
for i in range(len(arms)):
    ts = base + i * self._dt
    self._action_queue.append(ts, arms[i])
```

- 时间戳从 `max(当前时间, 最后一个已排队 action + dt)` 开始，保证新 chunk 接在队列末尾
- `dt = 1 / control_hz`
- 非阻塞，推入后立即返回

**`_exec_thread`**：

```python
while not stop:
    entry = action_queue.first_after(time.time())
    if entry is None:
        sleep(0.001)
        continue
    ts, action = entry
    sleep(max(0, ts - time.time()))   # 等到计划执行时刻
    execute_action(action)             # 调用 SDK set_end_pose + set_gripper
```

- 只向前看：用 `first_after(now)` 找下一个待执行的 action
- 过期的 action（`ts <= now`）自然被跳过，不需要 popleft 或标记
- 查询和执行互不干扰：查询在整个 deque 上 bisect，执行线程只看未来

**`wait_condition`**：

```python
def _wait(self, condition):
    threshold = condition["action_queue_remaining"]
    while not stop:
        if action_queue.count_after(time.time()) <= threshold:
            return
        sleep(0.0005)
```

- `count_after(now)` 返回 `ts > now` 的 action 数量
- 阻塞直到剩余 action ≤ threshold，然后 `get_obs` 继续查询并返回

### get_obs

```python
def get_obs(slave_state_ts, master_state_ts, image_ts, wait_condition):
    if wait_condition:
        self._wait(wait_condition)

    latest_ts = min(所有需要的 buffer 的 latest_ts)

    if slave_state_ts:
        # 查 pose_l, pose_r, gripper_l, gripper_r → slave_state (N, 14)

    if master_state_ts:
        # 查 action_queue → master_state (N, 14)
        # 动作队列为空时 fallback 到 slave_state

    if image_ts:
        # 查 image_face, image_left, image_right → images (N, H, W, 3)

    return {slave_state?, master_state?, images?}
```

- `latest_ts` = 所有**需要的** buffer 的最新时间戳的 min（不需要的 buffer 不参与）
- 三个 `*_ts` 参数都是可选的，不传则不返回对应字段（减少不必要的网络传输）
- `master_state_ts` 支持正偏移（未来），查的是动作队列中已排队但尚未执行的 action

## 时钟系统

| 数据源 | 时间戳来源 | 频率 |
|--------|-----------|------|
| pose (left/right) | SDK `header.stamp` | ~250Hz |
| gripper (left/right) | FIFO 配对 pose 的 SDK 时间戳 | ~250Hz |
| image (face/left/right) | SDK `header.stamp` | ~30Hz |
| action queue | `time.time()` (wall clock) | control_hz |

SDK 时间戳和 wall clock 之间有 ~5ms 偏移（SDK 略慢）。`lookup_nearest` 的 clamp 行为确保了这个偏移不会导致查询失败——查询时间戳落在 action queue 范围之外时返回端点值，而不是抛异常。

## 验证结果

### 测试脚本

| 脚本 | 说明 |
|------|------|
| `scripts/tests/module/x1pro_server_sync.py` | 同步模式 e2e（WebSocket transport） |
| `scripts/tests/module/x1pro_server_async.py` | 异步模式 e2e（WebSocket transport） |

### 测试参数

```
control_hz = 100Hz
policy_hz  = 20Hz
chunk_size = 100 steps (1.0s)
infer_delay = 200ms (模拟推理)
async_threshold = 40 steps (400ms)
circle: center=(0.1, 0.0, 0.2), radius=0.1, period=5s
iterations = 10 (10s = 2 圈)
```

### 同步模式验证

**循环**：`get_obs(wait_condition={"action_queue_remaining": 0})` → 200ms 推理 → `execute`

**结果**：

| 指标 | WebSocket (无 image) | WebSocket (有 image) |
|------|---------------------|---------------------|
| 每 iter 耗时 | 1.387s | 1.592s |
| overhead (减去 chunk + infer) | 0.187s | 0.392s |

- master 画出完整圆（2 圈），Y/Z 正弦曲线正确
- slave 跟随 master 画圆，但每 chunk 之间有停顿（同步模式预期行为）
- 传 image 增加 ~0.2s/iter 的网络开销

### 异步模式验证

**循环**：`get_obs(wait_condition={"action_queue_remaining": 40})` → 200ms 推理 → `execute`（append 到队列）

**结果**：

| 指标 | 同步 (无 image) | 异步 (无 image) |
|------|----------------|----------------|
| 每 iter 耗时 | 1.387s | 1.101s |
| 总时间 (10 iter) | 13.9s | 11.0s |

- **1.101s/iter < 1.2s**（chunk 1.0s + infer 0.2s）→ 机器人运动**无中断**
- master 画出完整圆，slave 比 sync 模式更连续（弧段间间隙更小）
- `wait_condition={"action_queue_remaining": 40}` 正确工作：队列剩 40 步（400ms）时返回 obs，200ms 推理 + ~187ms 网络开销被 400ms 覆盖

### 验证结论

1. **`get_obs` 正确性** — slave_state / master_state / images 的形状、值、时间戳对齐均正确
2. **`execute` 正确性** — action 按时间戳间隔执行，timing 准确（100ms chunk 实际 96ms）
3. **`wait_condition` 正确性** — 同步（threshold=0）和异步（threshold=40）均正确阻塞
4. **master_state 查询** — 支持历史（负偏移）和未来（正偏移），动作队列为空时 fallback 到 slave_state
5. **可选字段** — 不传 `image_ts` 时不返回图像，减少 ~0.2s/iter 网络开销
6. **异步执行** — 新 chunk 无缝 append 到队列，机器人运动不中断
