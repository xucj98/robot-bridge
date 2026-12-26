# x2robot SDK 流式接口基准测试与设计决策

> Bench 快照：测于 2026-06 下旬、x1pro 多进程重构（2026-07-01, acd3460）之前。
> 流并发结论（§5.2）与 buffer 容量（§5.3）仍然有效；夹爪配对方案（§3/§5.4）
> 与 ActionExecutor（§5.6）已被后续实现取代，保留作历史论证。

本文档记录了在改造 robot server 使用流式 API 过程中进行的基准测试结果,
以及基于这些结果做出的关键设计决策。

所有测试在 X1 Pro 机器人本机上运行（ssh x1pro）, 使用
`~/Projects/sdk_robot/.venv` 环境, 连接 `x2://127.0.0.1:50051`。

## 测试脚本

| 脚本 | 用途 |
|------|------|
| `scripts/bench/x2robot-x1pro-sdk-stream/bench_stream_fps.py` | 测量各流式接口的帧率、SDK 时间戳可用性、wall time vs SDK time 的稳定性 |
| `scripts/bench/x2robot-x1pro-sdk-stream/bench_ts_alignment.py` | 验证不同数据源的 SDK 时间戳是否在同一时钟轴上, 测量跨源时间偏移 |
| `scripts/bench/x2robot-x1pro-sdk-stream/bench_gripper_ts_matching_2t.py` | 两线程方案的夹爪时间戳配对测试 (pose 队列 + gripper 队列, gripper 线程内 drain) |
| `scripts/bench/x2robot-x1pro-sdk-stream/bench_gripper_ts_matching_3t.py` | 三线程方案的夹爪时间戳配对测试 (pose producer + gripper producer + matcher, 最终采用) |
| `scripts/bench/x2robot-x1pro-sdk-stream/bench_all_streams_stress.py` | stream 并发压力测试, 支持 `--level all` (14 stream) 和 `--level minimal` (7 stream) |
| `scripts/bench/x2robot-x1pro-sdk-stream/bench_poll_all.py` | 单次 poll (非 stream) 压力测试, 所有数据源以指定频率轮询 |

运行方式:

```bash
ssh x1pro
cd ~/Projects/sdk_robot
.venv/bin/python ~/Projects/robot-bridge/scripts/bench/x2robot-x1pro-sdk-stream/bench_stream_fps.py --sdk-url x2://127.0.0.1:50051 --duration 5
.venv/bin/python ~/Projects/robot-bridge/scripts/bench/x2robot-x1pro-sdk-stream/bench_ts_alignment.py --sdk-url x2://127.0.0.1:50051 --duration 5
.venv/bin/python ~/Projects/robot-bridge/scripts/bench/x2robot-x1pro-sdk-stream/bench_gripper_ts_matching_2t.py --sdk-url x2://127.0.0.1:50051 --duration 5
.venv/bin/python ~/Projects/robot-bridge/scripts/bench/x2robot-x1pro-sdk-stream/bench_gripper_ts_matching_3t.py --sdk-url x2://127.0.0.1:50051 --duration 50
```

> 注: 以下数值为单次运行的快照, 受系统负载影响会有波动。关键结论
> (FPS 量级、时间戳可用性、时钟轴一致性) 是稳定的。

## 背景

在改造 robot server 支持异步 VLA 推理时, 我们需要:

1. 按时间戳查询历史 state (而非每次只拿当前帧), 以构建连续的 state history
2. 知道每个数据帧的精确采集时间 (SDK 时间戳), 而非网络到达时间
3. 解决夹爪数据没有 SDK 时间戳的问题

为此, 我们需要验证:
- 各流式接口的帧率是否足够
- SDK 时间戳是否可用且稳定
- 不同数据源的时间戳是否在同一时钟轴上
- 夹爪数据如何获得时间戳

## 1. 流式接口帧率与时间戳可用性

**脚本**: `bench_stream_fps.py`
**条件**: 5 秒采样, 在机器人本机运行

### 结果

| 数据源 | 接口 | FPS | 有 SDK 时间戳 | SDK interval std | Wall interval std |
|--------|------|----:|:---:|---:|---:|
| 左臂 end pose | `left_arm.get_end_pose_stream()` | 250 | ✅ | 0.08ms | 0.41ms |
| 右臂 end pose | `right_arm.get_end_pose_stream()` | 250 | ✅ | 0.07ms | 0.37ms |
| 左夹爪 joint states | `left_gripper.get_joint_states_stream()` | 250 | ❌ | — | 0.41ms |
| 右夹爪 joint states | `right_gripper.get_joint_states_stream()` | 250 | ❌ | — | 0.30ms |
| 左臂 joint states | `left_arm.get_joint_states_stream()` | 250 | ❌ | — | 0.32ms |
| 右臂 joint states | `right_arm.get_joint_states_stream()` | 250 | ❌ | — | 0.40ms |
| 头部相机 RGB | `head_camera.get_rgb_video_stream()` | 30 | ✅ | 1.98ms | 3.19ms |
| 左腕相机 | `left_arm_camera.get_video_stream()` | 30 | ✅ | 2.08ms | 2.17ms |
| 右腕相机 | `right_arm_camera.get_video_stream()` | 30 | ✅ | 2.42ms | 2.68ms |

### 关键发现

1. **臂端位姿流**: 250Hz, SDK 时间戳可用且极其稳定 (std~0.08ms), 远优于 wall time (std~0.41ms)。
2. **相机流**: 30Hz, SDK 时间戳可用, 稳定性良好 (std~2ms)。
3. **所有 JointState 流的 `header` 字段为 `None`**: 包括夹爪和手臂的 `get_joint_states_stream()`。
   ROS publisher 没有填充 `header.stamp`, 这是 SDK/固件层面的问题, 应用层无法解决。
4. **Wall time 不稳定**: 即使在本机运行, wall interval 的抖动也明显大于 SDK time (0.41ms vs 0.08ms)。
   因此时间对齐必须使用 SDK 时间戳, 不能依赖 wall time。
5. **`GripperPosition` (from `get_position_stream()`)** 连 `header` 属性都没有, 同样无法获得时间戳。

### 时间戳读取方式

```python
# PoseStamped / CompressedImage (有 header.stamp):
ts = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9

# JointState / GripperPosition (header 为 None 或不存在):
# 无法获取 SDK 时间戳
```

## 2. 跨数据源时间戳对齐验证

**脚本**: `bench_ts_alignment.py`
**条件**: 5 秒采样, pose 和 image 共 5 个流同时运行

### 动机

之前遇到过某相机 SDK 的时间戳是相机开机时间而非系统时间, 导致不同数据源不在同一时钟轴上。
必须确认 x2robot SDK 的所有数据源是否共享同一时钟。

### 结果

**所有数据源的 SDK 时间戳都在同一个 Unix 时间戳时钟轴上** (约 1782484308.x), 不是各自的开机时间。

#### 各源 wall offset (wall - SDK, 反映传输与处理延迟)

| 数据源 | wall offset (ms) |
|--------|------------------:|
| pose_left | 1.17 |
| pose_right | 0.90 |
| image_face | 17.13 |
| image_left | 2.84 |
| image_right | 2.84 |

头部相机传输延迟最大 (~17ms), 因数据量大 (~194KB/帧)。

#### 跨源 SDK 时间戳偏移 (在匹配的 wall time 时刻)

| 源对比 | mean offset (ms) | std (ms) |
|--------|------------------:|----------:|
| pose_left vs pose_right | +0.03 | 0.36 |
| pose_left vs image_left | +1.55 | 9.70 |
| pose_left vs image_right | +1.50 | 9.84 |
| pose_left vs image_face | +16.09 | 10.00 |

- **左右臂 pose** 几乎完美对齐 (同一 250Hz 控制循环)
- **腕部相机** 与 pose 基本对齐 (~1.5ms 偏移)
- **头部相机** 偏移较大 (~16ms), 可能是编码/传输延迟, 但仍在同一时钟轴
- **跨源 std ~10ms 的原因**: 这是按 wall time 最近邻匹配带来的量化误差,
  不是时钟漂移。相机 30Hz (33ms 间隔) 而 pose 250Hz (4ms 间隔),
  最近邻匹配的最大量化误差为半个相机帧周期 (~16ms), 与观测到的 std 一致。

### 结论

**所有数据源的 SDK 时间戳在同一时钟轴上, 可以安全地跨源按时间戳查询对齐。**
头部相机的 16ms 偏移是固定偏置, 对于 20Hz policy (50ms 间隔) 可以接受。

## 3. 夹爪时间戳配对方案 （已舍弃， 改为记录数据到达时间， 以减少系统的复杂度和CPU消耗， 之前验证过 OFFSET = WALL - SDK 只有 ~2ms， 可以接受）

**脚本**: `bench_gripper_ts_matching_2t.py`, `bench_gripper_ts_matching_3t.py`
**条件**: 三线程方案 50 秒 (12500 帧), 两线程方案 5 秒 (1249 帧)

### 问题

夹爪数据 (`get_position_stream()`) 没有 SDK 时间戳, 但臂端位姿 (`get_end_pose_stream()`) 有。
两者都是 250Hz。需要一种方法给夹爪数据打上时间戳。

### 方案对比

#### 方案 A: latest_sdk_ts (已否决)

pose 线程持续更新 `latest_sdk_ts`, 夹爪帧来时读取当前值。

**问题**: 两个独立 stream 帧率不完全同步, 17% 的帧时间戳重复 (同一个 pose ts 被多个夹爪帧使用),
导致 SDK interval 出现 0ms (重复) 和 8ms (跳帧), std 从 0.15ms 涨到 2.36ms。

#### 方案 B: FIFO 队列 + latest_sdk_ts (已否决)

pose 线程将时间戳推入队列, 夹爪帧来时 pop 一个。

**问题**: 虽然 std 恢复到 0.15ms, 但无法统计真实的队列积压/不足情况,
因为 gripper 的消费和配对耦合在一起, 看不到队列长度。

#### 方案 C: FIFO 双队列 + 独立 matcher (三线程, 当时选定)

三个线程:
- **pose producer**: 消费 `get_end_pose_stream()`, 将 SDK 时间戳推入 `pose_queue`
- **gripper producer**: 消费 `get_position_stream()`, 将夹爪位置推入 `gripper_queue`
- **matcher**: 使用 Condition 等待, 当两个队列都非空时各 pop 一个配对, 将
  (pose_sdk_ts, gripper_position) 写入输出环形缓冲区

**优势**: matcher 用 Condition notify 驱动, 数据一到就立刻配对, 延迟最小。
同时能准确统计两个队列的长度分布。

### 三线程方案结果 (50 秒, 12500 帧)

| 指标 | 左侧 | 右侧 |
|------|------:|------:|
| matched frames | 12500 | 12500 |
| SDK FPS | 250.0 | 250.0 |
| SDK interval mean | 4.00ms | 4.00ms |
| SDK interval min | 3.24ms | 3.34ms |
| SDK interval max | 4.79ms | 4.79ms |
| SDK interval std | **0.08ms** | **0.07ms** |
| pose qlen dist | {1: 12500} | {1: 12500} |
| gripper qlen dist | {1: 12499, 2: 1} | {1: 12500} |
| backlog (pose ahead) | 0 | 0 |
| deficit (gripper ahead) | 0-2 (极少) | 0 |

### 两线程方案结果 (对比, 5 秒)

两线程版本中, gripper 线程收到帧后先入队再 drain, 能看到更真实的队列积压:

| 指标 | 左侧 | 右侧 |
|------|------:|------:|
| matched frames | 1249 | 1249 |
| SDK interval std | 0.07ms | 0.07ms |
| pose qlen dist | {1: 843, 2: 405, 3: 1} | {1: 1092, 2: 156, 3: 1} |
| gripper qlen dist | {1: 1247, 2: 1, 3: 1} | {1: 1247, 2: 1, 3: 1} |
| backlog max | +2 (1 次) | +2 (1 次) |
| deficit max | +2 (1 次) | +2 (1 次) |

两线程版本中, gripper 线程收到帧后先入队再 drain, 理论上能看到更真实的队列积压,
但实测中两种方案的队列积压都很小 (大部分 qlen=1)。两线程的配对结果和时间戳质量与三线程等价。

### 当时的选择: 三线程方案（后被墙钟时间戳取代）

选择三线程的原因:
1. **配对延迟最小**: matcher 用 Condition notify 驱动, 数据一到就配对
2. **队列积压极小**: 50 秒内 deficit 最多 2 次, 其余全部 qlen=1
3. **时间戳质量与原始 pose stream 一致**: SDK interval std ~0.08ms, 无重复, 无非单调
4. **帧率漂移可忽略**: 两个 stream 50 秒内帧数差 ≤ 1 帧

### Deficit 处理策略

matcher 线程在两个队列都非空时才配对, 否则通过 `Condition.wait(timeout=0.001)` 等待。
wait 会被 pose/gripper producer 的 `notify()` 唤醒, 也会每 1ms 超时唤醒一次检查队列状态。
实测中 deficit 极其罕见 (50 秒内 0-2 次), 且等待都在一个帧周期 (~4ms) 内完成。

## 4. 并发压力测试：stream 全开 vs minimal vs poll

### 背景

为支持 recorder 功能, 需要同时订阅 14 路 stream (pose × 2, gripper × 2, joint × 2, joint_gripper × 2, head, lift, odom, image × 3)。
之前的基准测试 (第 1-3 节) 都是逐个 stream 或少量 stream 同时运行, 未测试全开的场景。

### 测试脚本

| 脚本 | 用途 |
|------|------|
| `bench_all_streams_stress.py` | stream 全开压力测试, 支持 `--level all` (14 stream) 和 `--level minimal` (7 stream: 3 image + 2 pose + 2 gripper) |
| `bench_poll_all.py` | 单次 poll (非 stream) 压力测试, 所有数据源以 60Hz 轮询 |

### 4.1 stream minimal (7 路) — 正常

单连接, 7 个线程, 同时运行 pose_l, pose_r, gripper_l, gripper_r, image_face, image_left, image_right。

**本机运行 (连接 x2://x1pro.example.org:50051):**

| Stream | FPS | wall_intvl p95 | wall_offset p95 |
|--------|----:|---------------:|----------------:|
| pose_l | 250 | 12.5ms | -0.8ms |
| pose_r | 250 | 11.1ms | -4.1ms |
| gripper_l | 250 | 11.1ms | — |
| gripper_r | 250 | 11.4ms | — |
| image_face | 30 | 47.0ms | 24.8ms |
| image_left | 30 | 71.7ms | 57.6ms |
| image_right | 30 | 44.3ms | 0.4ms |

**机器人上运行 (x2://127.0.0.1:50051), 3 轮交替测试:**

| 轮次 | pose_l | pose_r | gripper_l | gripper_r | image |
|------|--------|--------|-----------|-----------|-------|
| 1 | 250 | 250 | 250 | 48 | 30 |
| 2 | 250 | 250 | 250 | 65 | 30 |
| 3 | 250 | 250 | 250 | 250 | 30 |

minimal 集合基本稳定, gripper_r 偶有抖动但能恢复。

### 4.2 stream all (14 路) — 严重退化

单连接, 14 个线程, 全部 stream 同时运行。

**本机运行:**

| Stream | 期望 FPS | 实际 FPS | 状态 |
|--------|---------|---------|------|
| pose_l | 250 | 250 | ✅ |
| pose_r | 250 | 250 | ✅ |
| gripper_l | 250 | 250 | ✅ |
| gripper_r | 250 | **9** | ❌ |
| joint_l | 250 | 250 | ✅ |
| joint_r | 250 | 250 | ✅ |
| joint_gripper_l | 250 | **23** | ❌ |
| joint_gripper_r | 250 | 250 | ✅ |
| head | 50 | **17** | ❌ |
| lift | 250 | 250 | ✅ |
| odom | 50 | 50 | ✅ |
| image_face | 30 | 30 | ✅ |
| image_left | 30 | 30 | ✅ |
| image_right | 30 | **14** | ❌ |

本机运行有 4 个 stream 退化 (gripper_r, joint_gripper_l, head, image_right)。

**机器人上运行, 3 轮交替 (minimal → all → minimal → all → minimal → all):**

| 轮次 | all 退化的 stream | 退化 FPS 范围 | minimal 是否恢复 |
|------|------------------|-------------|----------------|
| 1 | pose_r, gripper_r, jg_r | 12-14Hz | ✅ |
| 2 | pose_r, gripper_l, gripper_r, jg_l, jg_r, image_right | 7-19Hz | ✅ |
| 3 | pose_l, pose_r, gripper_l, jg_l | 15-28Hz | ✅ |

关键发现:
1. **每次 all 之后 minimal 仍能恢复** — 不是永久性损坏, 是并发压力导致的退化
2. **退化 stream 不固定** — 每次哪个 stream 退化是随机的
3. **机器上退化比本机严重** — 14 stream 全开时机器人 CPU 负载过高

### 4.3 poll 方式 (非 stream) — 不可行

单次 `get_*()` 轮询, 12 个数据源各 60Hz, 单连接。

| 数据源 | 目标 Hz | 实际 FPS | call_time p50 | 错误 |
|--------|--------|---------|--------------|------|
| pose_l | 60 | 45 | 1.7ms | "No recent data" |
| gripper_l | 60 | **14** | **55ms** | — |
| head | 60 | **15** | **58ms** | — |
| lift | 60 | **12** | **67ms** | — |
| image_face | 60 | **14** | **51ms** | — |
| image_right | 60 | **14** | **64ms** | — |

poll 方式的问题:
1. **call_time 过高**: gripper/head/lift/odom/image 的单次调用耗时 50-67ms, 远超 60Hz 间隔 (16.7ms)
2. **大量 "No recent data" 错误**: pose/joint 频繁报错, SDK 内部缓存机制不适合高频 poll
3. **无法满足 recorder 60Hz 需求**: 实际只能达到 12-15Hz

### 4.4 结论

1. **stream 优于 poll**: stream 是推送模式, 数据准备好就推; poll 是请求-响应, 每次有 RPC 开销且受 SDK 缓存限制
2. **7 stream (minimal) 稳定可用**: pose + gripper + image 的组合在机器上和本机都能稳定运行
3. **14 stream (all) 不可靠**: 机器上 CPU 负载过高, SDK 内部线程被饿化, 部分 stream 退化到 7-28Hz
4. **SDK 无法调整 stream 频率**: `get_*_stream()` 接口只有 `timeout` 参数, 不支持降频
5. **recorder 的额外 stream (joint/head/lift/odom) 不能与运行时 stream 同时常开** — 需要按需订阅或使用独立连接

## 5. 设计决策总结

基于以上测试结果, robot server 的设计决策如下:

### 5.1 使用流式 API 而非 poll API

- 流式 API 提供连续的高频数据 (250Hz state, 30Hz image)
- poll API 每次调用有 RPC 往返延迟 (50-67ms for gripper/head/lift/image), 无法满足高频采集需求
- poll API 在高频并发调用时报 "No recent data" 错误
- 流式 API 的 SDK 时间戳更稳定 (std ~0.08ms vs wall time ~0.41ms)

### 5.2 stream 并发上限

- 7 stream (minimal: pose × 2 + gripper × 2 + image × 3) 稳定可用
- 14 stream (all) 在机器上会导致部分 stream 退化 (7-28Hz), 不可靠
- recorder 的额外 stream (joint/head/lift/odom) 不应与运行时 stream 共用连接常开

### 5.3 缓冲区容量

| 数据类型 | 频率 | 缓冲区容量 | 时间跨度 |
|----------|-----:|-----------:|---------:|
| state (pose, gripper) | 250Hz | 1000 | 4 秒 |
| image | 30Hz | 120 | 4 秒 |

4 秒的历史数据足以覆盖 policy 所需的 state history (通常 < 1 秒)。

### 5.4 夹爪时间戳: 三线程 FIFO 配对（已舍弃）

- 每侧 (left/right) 独立的三线程: pose ts producer + gripper producer + matcher
- FIFO 配对, 用 pose 的 SDK 时间戳作为夹爪的时间戳
- 左右分开, 各自的 pose stream 给各自的 gripper 打戳

### 5.5 get_obs 接口: 按时间戳查询

```python
controller.get_obs(
    slave_state_ts=[-0.1, -0.08, -0.06, -0.04, -0.02, 0.0],  # 相对于 latest_ts 的偏移
    image_ts=[0.0],
)
```

- `t=0` = 所有缓冲区最新帧的 **最小** SDK 时间戳 (确保每个 buffer 都能服务查询)
- 每个时间戳在各缓冲区中做 nearest 查找
- 请求超出缓冲区范围时报错 (不静默 clamp)
- 返回格式统一: `slave_state` (N, 14), `images[key]` (N, H, W, 3), 即使 N=1 也带时间维度

### 5.6 ActionExecutor: 绝对时间对齐（机制已被取代）

修复了原有 ActionExecutor 的定时问题: `time.sleep(self._dt)` 改为
`time.sleep(remaining)`, 其中 `remaining = self._dt - elapsed`。
这确保每步的起始间隔固定为 `1/control_hz`, 不受 `execute_one_step` 耗时影响。

> ActionExecutor 类已不存在：执行现在是独立进程的 tick 循环 + 前后插值
> （`x1pro/exec_worker.py`），"固定间隔"这一目标以新机制延续。
