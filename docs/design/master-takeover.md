# 主臂接管与遥操设计文档

> **历史设计提案**（2026-07 初），保留其设计论证（通信模式选型、统一 action
> buffer、时钟/延迟估计的推导），不再逐条同步；as-built 描述见
> [x1pro-server.md](x1pro-server.md) 与代码。与提案不同的落地细节：
> transport 为 `websocket.py`/`udp.py`/`codec.py`（无 base 类）；
> `TimestampedBuffer` 是 `append`（单调）与 `insert`（乱序）并存而非改造 append；
> 无 `--udp-port` 参数（UDP=TCP+1，且仅 controller 覆写 `on_udp`——现名，提案中叫 `handle_udp`——才监听）；
> scheduler 收 master 推流用**临时端口**（经 `start_state_push` 告知），不占任何
> server 的 TCP+1；退出 teleop 是 `set_mode("idle")` 而非 `end_pose`；
> `ros2_container` 是代码常量非配置项；scheduler 落地为
> `openpi_sm2sm_async_takeover` / `openpi_smp2smp_takeover`（非 takeover.py）。
> 文末"待验证"各条均已解决（见各条内注）。

## 概述

X1 Pro 系统由从臂（slave, `x1pro`, x1pro.example.org）和主臂（master, `x1pro-m`, policy.example.org）组成。自主运行时，scheduler 调用 policy server 驱动从臂。接管时，人操作主臂，主臂状态实时转发到从臂执行。

核心设计目标：

1. **统一 controller 接口** — master 和 slave controller 都实现 `get_obs` + `execute`，不引入新的接口方法
2. **统一 action buffer** — TCP（自主）和 UDP（遥操）共用同一个 buffer 和 exec_worker，仅填充策略不同
3. **低延迟遥操** — UDP fire-and-forget，jitter buffer + 插值，无需 RTT 测量或 NTP
4. **scheduler 只做转发** — 不参与时钟转换，所有时序逻辑在 slave 端

## 架构

```
                         ┌──────────────────┐
                         │  Policy Server   │
                         │  (WebSocket)     │
                         └────────┬─────────┘
                                  │ predict()
                         ┌────────▼─────────┐
                         │    Scheduler     │
                         │                  │
                         │ TCP+UDP to both  │
                         └──┬───────────┬───┘
                            │           │
                   TCP+UDP  │           │  TCP+UDP
                            │           │
       ┌────────────────────▼──┐     ┌──▼─────────────────────┐
       │  Slave Server         │     │  Master Server         │
       │  x1pro :9946          │     │  x1pro-m :9948         │
       │  (TCP + UDP)          │     │  (TCP + UDP)           │
       │                       │     │                        │
       │ TCP: get_obs,         │     │ TCP: get_obs,          │
       │   execute,            │     │   execute(align),      │
       │   recording           │     │   set_teleop           │
       │ UDP: push_action      │     │ UDP: state_push        │
       │   (recv, sched→slave) │     |   (send, master→sched) │
       └───────────────────────┘     └────────────────────────┘
```

### 服务部署

| 服务 | 机器 | 端口 | 协议 | 说明 |
|------|------|------|------|------|
| Slave Server | x1pro (x1pro.example.org) | 9946 TCP + 9947 UDP | WebSocket + UDP | 从臂控制 + 录制 |
| Master Server | x1pro-m (policy.example.org) | 9948 TCP + 9949 UDP | WebSocket + UDP | 主臂状态读取 + 对齐 + 模式切换 |
| Policy Server | GPU 机器 | 8000 | WebSocket | 策略推理（已有） |
| Scheduler | 任意 | - | - | 居中调度（已有） |

## 通信模式

系统有两种通信需求，特质完全不同：

| 模式 | 延迟要求 | 可靠性 | 协议 | 场景 |
|------|---------|--------|------|------|
| **同步调用** | 宽松 (~100ms) | 必须可靠、有序 | WebSocket (TCP) | get_obs, execute(queued), recording, align, set_teleop |
| **Fire-and-forget** | 严格 (<20ms) | 可丢包, 只要最新 | UDP | teleop: master_state → scheduler → slave_execute |

遥操热路径是 `master_state → scheduler → slave_execute`，100Hz，两个网络跳。WebSocket 同步调用每帧 2 次 request-response ≈ 4-8ms，且 TCP head-of-line blocking 丢包时卡 ~200ms。UDP one-way send ≈ 1ms，丢包跳过一帧即可。

## 统一 Action Buffer

### 核心洞察

TCP 和 UDP 不是两套系统，而是**同一个 buffer 的两种填充策略 + 同一个 exec_worker 的统一采样**。

```
                    ┌──────────────────────────────────┐
                    │       Action Buffer              │
                    │  (TimestampedBuffer, 共用)        │
                    │                                  │
  TCP fill:         │  (T+dt, a1) (T+2dt, a2) ...      │
  顺序, 全在未来      │                                  │
                    │  UDP fill:                       │
  UDP fill:         │  (ts1, a1) (ts3, a3) ...         │
  按 master 发出     │  (可能有 gap, 不保证连续)           │
  时间, 可能有 gap    │                                  │
                    └──────────────┬───────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │   Exec Worker (tick-based)       │
                    │   tick @ control_hz              │
                    │   sample(now) → 插值 → execute    │
                    │   (TCP 和 UDP 完全相同)            │
                    └──────────────────────────────────┘
```

### 填充策略

**TCP（自主模式）— 顺序往后填：**

scheduler 调用 `execute([a1, a2, ..., aN])`，controller 分配时间戳并推入 exec_queue：

```python
def execute(self, actions, blocking=False):
    base = max(time.time(), self._last_queued_ts)
    for i, row in enumerate(actions):
        ts = base + (i + 1) * self._dt
        self._exec_queue.put((ts, row))
```

结果：buffer 中 `(T+dt, a1), (T+2dt, a2), ...` 均匀、连续、全在未来。

**UDP（遥操模式）— 按 master 发出时间填，可能有 gap：**

master server 通过 UDP state push 发送 `{ts: master_clock, action}`，scheduler 原样转发到 slave 的 UDP 端口。slave 的 UDP handler 调用 `push_action`：

```python
def push_action(self, master_ts, action):
    slave_recv_ts = time.time()
    exec_ts = self._delay_estimator.convert(master_ts, slave_recv_ts)
    self._exec_queue.put((exec_ts, action))
```

结果：buffer 中 `(ts1, a1), (ts3, a3), ...` — 时间戳来自 master 时钟（均匀间隔），但丢包导致 gap。

**两者都往同一个 `_exec_queue` 推 `(ts, action)`。Exec_worker 不知道也不关心来源。**

### 乱序处理

UDP 包可能乱序到达。`_exec_queue` 是 `multiprocessing.Queue`（FIFO），不保证 ts 单调。Exec_worker drain 后往 `TimestampedBuffer` 插入时，如果 ts 非单调，会破坏 bisect 查询的正确性。

**方案：`TimestampedBuffer.append` 改用 `bisect.insort` 代替 `list.append`。**

```python
import bisect

class TimestampedBuffer:
    def insert(self, ts, data):
        idx = bisect.bisect_right(self._buf_ts, ts)
        self._buf_ts.insert(idx, ts)
        self._buf_data.insert(idx, data)
        # 淘汰逻辑不变
```

- `bisect.insort` 是 O(n)（list.insert 要 shift 后续元素），但 buffer 上限 300 条，shift ~2.4KB，完全可忽略
- 无新依赖，改动仅一行
- 替代方案：`sortedcontainers.SortedList`（O(log n) insert），但引入第三方依赖，且 300 条规模下 O(n) 和 O(log n) 无实际差异
- LAN 上 UDP 乱序极少见，但 `bisect.insort` 保证正确性

同时新增查询方法：

```python
def last_at_or_before(self, ts) -> tuple[float, Any] | None:
    """返回 ts <= target 的最后一条，无则 None。"""
    idx = bisect.bisect_right(self._buf_ts, ts) - 1
    if idx < 0:
        return None
    return self._buf_ts[idx], self._buf_data[idx]

def first_strictly_after(self, ts) -> tuple[float, Any] | None:
    """返回 ts > target 的第一条，无则 None。"""
    idx = bisect.bisect_right(self._buf_ts, ts)
    if idx >= len(self._buf_ts):
        return None
    return self._buf_ts[idx], self._buf_data[idx]
```

### 采样策略（统一，TCP 和 UDP 相同）

Exec_worker 每次 tick 调用 `buffer.sample(now)`，用 before/after 插值：

```python
def sample(buffer, now):
    before = buffer.last_at_or_before(now)   # (ts, data) or None
    after  = buffer.first_strictly_after(now) # (ts, data) or None

    if before and after:
        # 正常: 两个已知点之间, 线性插值
        alpha = (now - before.ts) / max(after.ts - before.ts, 1e-9)
        alpha = max(0.0, min(1.0, alpha))
        return lerp(before.data, after.data, alpha)

    if before and not after:
        # 没有未来数据: hold (不发指令, slave 自然保持上一目标)
        # stale 检查由 exec_worker 处理
        return None

    # 还没有数据
    return None
```

**为什么 TCP 也用插值：**

当前 exec_worker 是 event-driven（阻塞等 action，到点执行）。改为 tick-based 后，每 10ms tick 一次，在两个 action 之间插值。这比原来更好 — slave controller 收到连续平滑的目标流，而非 10ms 间隔的阶跃目标。对于已经做了 `interpolate_actions(factor=5)` 的 async scheduler，action 本身就在 100Hz，插值 alpha 接近 0 或 1，行为与原来等价。

## 时钟与延迟估计

### 问题

三台机器，三个时钟：

```
master (x1pro-m)  →  scheduler (local PC)  →  slave (x1pro)
   clock M              clock S               clock X
```

遥操时 master 发出 action 带 `master_ts`（M 时钟），slave 需要用 `slave_now = time.time()`（X 时钟）查询 buffer。两个时钟不对齐。

### 方案：slave 端直接估计，不需要 RTT 或 NTP

Scheduler 只做 dumb forward，不做任何时钟转换。Slave 收到包后，用 master send time 和 slave receive time 直接估计：

```
apparent_delay = slave_recv_ts - master_ts
               = network_delay + clock_offset
```

两者耦合在一起，不需要分开。用 EMA 平滑吸收网络 jitter：

```python
class DelayEstimator:
    def __init__(self, buffer_delay=0.05, alpha=0.9999):
        self._buffer_delay = buffer_delay   # jitter buffer 延迟 (50ms)
        self._alpha = alpha                 # EMA 衰减系数, 越接近 1 越稳定
        self._weight = 0.0
        self._sum = 0.0

    def convert(self, master_ts, slave_recv_ts):
        apparent = slave_recv_ts - master_ts
        self._weight = 1.0 + self._weight * self._alpha
        self._sum = apparent + self._sum * self._alpha
        smoothed = self._sum / self._weight
        # master_ts + smoothed_delay 把 master 时钟转到 slave 时钟域
        # + buffer_delay 加上 jitter buffer
        return master_ts + smoothed + self._buffer_delay
```

**EMA 公式说明：**

这是带归一化的指数加权移动平均。`weight` 和 `sum` 同时累积，`smoothed = sum / weight` 保证早期样本不会获得不合理的高权重。

- 第 1 帧：weight=1, smoothed=apparent₁（首帧权重 100%，但后续迅速稀释）
- 第 2 帧：weight≈2, smoothed≈(apparent₂ + apparent₁)/2（两帧各 ~50%）
- 第 N 帧（N 大时）：weight→1/(1-α)=10000，新帧权重→(1-α)=0.0001

**为什么 alpha=0.9999：**

网络 jitter 200ms 很常见。新帧对 smoothed 的影响 ≈ `(1-α) × jitter = 0.0001 × 200ms = 0.02ms`，相对 50ms buffer 完全可忽略。如果用 alpha=0.95（我原来的错误值），同样 jitter 会造成 `0.05 × 200ms = 10ms` 偏移，显著影响执行时序。

时间常数 = 1/(1-α) = 10000 帧 = 100 秒（@100Hz）。收敛慢但 50ms buffer 吸收收敛期误差。

### 为什么能工作

1. **`master_ts` 均匀间隔**（master 100Hz 发出）→ buffer 时间戳均匀，不受网络 jitter 影响
2. **`smoothed` 包含 clock_offset + 平均网络延迟** → 把 master 时钟转到 slave 时钟域
3. **EMA 抑制 jitter** → 200ms jitter 只影响 smoothed 0.02ms (alpha=0.9999)
4. **`buffer_delay` (50ms) 给插值余量** → 网络抖动 1-2ms 完全吸收

### 示例

```
master clock:  0     10    20    30    40    50    60    (ms)
master sends:  a0    a1    a2    (lost) a4    a5    a6

slave clock:   101   111   121          144   154   164  (recv, +100ms offset + ~1ms net)

D_smoothed:    101   101   101          101.2 101.2 101.2  (EMA barely moves)

exec_ts:       151   161   171          195   205   215    (master_ts + D + 50ms)
                                         ↑ gap: 171→195, 24ms span

exec_worker tick @100Hz (slave clock):
  151: a0
  161: a1
  171: a2
  181: lerp(a2, a4, 0.42)    ← 插值补缺
  191: lerp(a2, a4, 0.83)    ← 插值补缺
  195: a4
  205: a5
  215: a6
```

丢一帧，无感知。丢三帧，插值平滑过渡。

## 统一 Exec Worker

从 event-driven 改为 **tick-based**，TCP 和 UDP 完全共用：

```python
def exec_worker_main(sdk_url, exec_queue, stop_event, ready_event, control_hz):
    robot = connect(sdk_url)
    # set work mode + control mode (现有逻辑)

    buffer = TimestampedBuffer(maxlen=300)   # 3s @ 100Hz
    dt = 1.0 / control_hz
    next_tick = time.time()

    while not stop_event.is_set():
        # Drain: 把 queue 里所有待处理的 (ts, action) 取出来放进 buffer
        while True:
            try:
                ts, action = exec_queue.get_nowait()
            except queue.Empty:
                break
            buffer.insert(ts, action)

        # Tick at control_hz
        time.sleep(max(0, next_tick - time.time()))
        next_tick += dt
        now = time.time()

        # Sample: 有 before 和 after 就插值执行, 否则跳过
        before = buffer.last_at_or_before(now)
        after  = buffer.first_strictly_after(now)
        if before and after:
            alpha = (now - before[0]) / max(after[0] - before[0], 1e-9)
            action = before[1] * (1 - alpha) + after[1] * alpha
            _do_execute(robot, action)
```

没有未来数据时自然跳过（不调用 `set_end_pose`），slave 保持上一目标。不需要 stale 检测、homing 等额外逻辑。

### 插值说明

- 位置 xyz + 欧拉角 rpy + gripper 全部线性插值
- 10ms 间隔的相邻 action delta 很小，线性插值足够
- 不需要 quaternion SLERP（delta 太小，Euler 角线性插值精度够）
- slave arm 的 `set_end_pose` 是幂等的，重复发送同一目标无害

## Master Controller 设计

### 与 slave controller 的区别

| | X1ProController (slave) | X1ProMasterController (master) |
|---|---|---|
| 角色 | action 消费者（执行） | action 来源（人遥操）+ 对齐执行者 |
| `get_obs` | slave_state + images + master_state(from queue) | master_state (pose + gripper) |
| `execute` | 分配 ts，入 action queue | TOPPRA 规划，200Hz 流式 set_end_pose |
| `push_action` | 接收 UDP 遥操 action | 不需要 |
| image stream | 3 个相机 | 无 |
| recording | ROS2 bag | 无 |
| exec_worker | tick-based + 插值 | 无（master 不执行 policy action） |
| `set_mode` | 不需要 | 切换重力补偿 / SDK 末端控制 |

### SDK 接口

Master arm 使用 `robot.master_left_arm` / `robot.master_right_arm`（`MasterLeftArmStub` / `MasterRightArmStub`），与 slave 的 `robot.left_arm` / `robot.right_arm` 是不同的 stub 类。

**状态读取（stream）：**
- `master_left_arm.get_end_pose_stream()` → `PoseStamped` → 6-dim `[x,y,z,r,p,y]`
- `master_right_arm.get_end_pose_stream()` → `PoseStamped` → 6-dim
- `master_left_arm.get_gripper_state_stream()` → `GripperPosition` → 1-dim `position`
- `master_right_arm.get_gripper_state_stream()` → `GripperPosition` → 1-dim

**控制（对齐）：**
- `master_arm.set_control_mode(ManipulatorControlModeParam(mode=MANIPULATOR_END_POSE))`
- `master_arm.set_end_pose(Pose(...))` — **需要持续发送**（~200Hz），单次指令几乎不运动
- 参考实现：`move_arm_endpose_toppra()` in `sdk_robot/examples/quanta_x1/master_arm_control.py`

**模式切换（重力补偿）：**
Python SDK 不支持，需通过 ROS2 service：

```bash
# 切换到重力补偿/遥操 (mode 2)
docker exec ex001_master-debug-1 bash -c '
  source /opt/ros/jazzy/setup.bash
  source /opt/xr/bot/setup.bash
  ros2 service call /realtime_controller_manager/switch_controller_mode \
    protocol/srv/SwitchControllerMode "{mode: 2}"'

# 切换到 SDK 末端控制 (mode 19)
docker exec ex001_master-debug-1 bash -c '
  source /opt/ros/jazzy/setup.bash
  source /opt/xr/bot/setup.bash
  ros2 service call /realtime_controller_manager/switch_controller_mode \
    protocol/srv/SwitchControllerMode "{mode: 19}"'
```

已验证可用（mode 1 返回 status=1）。

### 进程架构

```
Main process (X1ProMasterController)
  ├── consumer thread            ← state stream → buffer
  ├── align thread (临时)         ← execute 时启动, TOPPRA 流式发送
  ├── state_push thread (临时)    ← start_state_push 时启动
  └── get_obs / set_mode

Stream worker process (同 slave 模式)
  └── 4 threads: master_left_arm / master_right_arm
        pose_l, pose_r (PoseStamped → 6-dim)
        gripper_l, gripper_r (GripperPosition → 1-dim)
```

不需要 exec_worker — master 不执行 policy action。对齐时 `execute` 在主进程的 align thread 中完成。

### `get_obs`

返回 `master_state = [pose_l(6), gripper_l(1), pose_r(6), gripper_r(1)]` = 14-dim，与 slave 的 `slave_state` 格式完全一致。

### `execute`（对齐）

```python
def execute(self, actions, blocking=False):
    # actions = [[pose_l(6), gripper_l(1), pose_r(6), gripper_r(1)]]
    target = actions[-1]  # 取最后一个作为目标
    # 1. ROS2 service: mode 19 (MASTER_ARM_POSE)
    # 2. 读 master 当前 pose
    # 3. TOPPRA + SLERP 规划轨迹 (参考 move_arm_endpose_toppra)
    # 4. 200Hz 流式 set_end_pose 直到目标
    # 5. blocking=True: 等收敛 (< 5mm)
```

### `set_mode`

```python
def set_mode(self, mode: str):
    """通用模式切换, 字符串由 controller 自行解释。"""
    if mode == "teleop":
        ros2_mode = 2   # TELEOPERATION / 重力补偿
    elif mode == "end_pose":
        ros2_mode = 19  # MASTER_ARM_POSE / SDK 末端控制
    elif mode == "idle":
        ros2_mode = 1
    else:
        raise ValueError(f"unknown mode: {mode}")
    # docker exec ex001_master-debug-1 ... ros2 service call ...
```

## 接管流程

### 自主 → 遥操

```
1. scheduler 检测到接管信号 (键盘 / 外部触发)
2. slave.get_obs(slave_state_ts=[0.0])          [TCP]  // 获取 slave pose
3. master.set_mode("end_pose")                   [TCP]  // 切 SDK 末端控制
4. master.execute([slave_pose], blocking=True)    [TCP]  // TOPPRA 对齐
5. master.set_mode("teleop")                     [TCP]  // 切重力补偿
6. master.start_state_push(scheduler_udp_addr)     [TCP]  // 启动 UDP 推送
7. → 进入遥操循环
```

### 遥操循环

```
loop @ 100Hz:
  1. master → [UDP push: {ts, action}] → scheduler (dumb forward)
  2. scheduler → [UDP forward: {ts, action}] → slave.push_action(ts, action)
  3. slave.push_action: exec_ts = delay_estimator.convert(ts, now)
  4. slave exec_queue.put((exec_ts, action))
  5. slave exec_worker tick: sample(now) → 插值 → set_end_pose
```

无 policy 调用，无 TCP 往返。总延迟 ≈ 50ms (buffer) + ~1ms (网络)。

### 遥操 → 自主

```
1. scheduler 检测到释放信号
2. master.stop_state_push()                       [TCP]
3. master.set_mode("end_pose")                    [TCP]  // 退出重力补偿
4. → 恢复自主循环 (policy → slave)
```

## Transport 层

### 新增 UDP

```
robot_bridge/transport/
  ├── __init__.py
  ├── websocket_server.py     # 已有, WebSocket 同步调用
  ├── websocket_client.py     # 已有, WebSocket 同步调用
  ├── udp_server.py           # 新增
  └── udp_client.py           # 新增
```

**UDP 协议（极简）：**

包格式用 msgpack：

```python
# execute / state push (scheduler → slave)
{"cmd": "execute", "ts": 1234567890.123, "action": [14 values]}

# state push (master → scheduler)
{"cmd": "state", "ts": 1234567890.123, "action": [14 values]}
```

- 无响应，无确认
- `ts` 是 master 的 `time.time()`（master 时钟域）
- 接收方用 `ts` + `slave_recv_ts` 做延迟估计

**UDPServer:**
- 绑定一个 UDP 端口
- 收到 packet → msgpack 解码 → 调 handler callback
- 可选: `start_push(addr, port, get_state_fn, hz)` — 持续推状态

**UDPClient:**
- `send(addr, port, data)` — 发送一个包
- 不需要接收（fire-and-forget）

## Server 设计

### 设计原则：server 只做 dispatch，不硬编码命令

当前 `server.py` 的 handler 里硬编码了每个 `cmd`（`get_obs`, `execute`, `start_recording`...）。每加一个 controller 专属命令就要改 server.py。改为 **dispatch 模式**：

```python
def make_handler(controller):
    def handler(request):
        cmd = request["cmd"]
        # 先尝试 controller 的 handle_{cmd} 方法
        method = getattr(controller, f"handle_{cmd}", None)
        if method is not None:
            return method(request)
        # fallback: 直接调同名方法 (向后兼容)
        method = getattr(controller, cmd, None)
        if method is not None:
            return method(**request.get("params", {}))
        return {"status": "error", "message": f"unknown cmd: {cmd}"}
    return handler
```

- server.py 不需要改，加新 controller 不需要改 server
- 每个 controller 自己定义支持哪些命令
- `set_mode` 只在 master controller 上实现，`start_recording` 只在 slave 上实现，互不干扰
- 旧的 `get_obs` / `execute` 等命令通过 fallback 自动兼容

### Controller 命令集

| 命令 | X1ProController (slave) | X1ProMasterController (master) |
|------|------------------------|-------------------------------|
| `get_obs` | ✓ | ✓ |
| `execute` | ✓ | ✓ |
| `is_idle` | ✓ | ✓ |
| `start_recording` / `stop_recording` / `is_recording` | ✓ | — |
| `push_action` | ✓ (UDP) | — |
| `set_mode` | — | ✓ |
| `start_state_push` / `stop_state_push` | — | ✓ |

### UDP 支持

Server 看 config 里有 `udp_port` 就开一个 UDP listener，收到包后调 `controller.handle_udp(data, addr)`。由 controller 决定怎么处理：

```python
def create_robot_server_from_config(config, host, ws_port, udp_port=None):
    controller = create_controller(config)

    ws_server = WebSocketServer(make_handler(controller), host, ws_port)

    if udp_port:
        def udp_handler(packet, addr):
            controller.handle_udp(packet, addr)
        udp_server = UDPServer(udp_handler, host, udp_port)
        return DualServer(ws_server, udp_server)
    return ws_server
```

- Slave controller 的 `handle_udp` → 解码 → `push_action(ts, action)`
- Master controller 不需要 `handle_udp`（它的 UDP 是 outbound state push，由 controller 内部线程发起，不经过 server）

### Controller 注册

`server.py` 的 `_CONTROLLERS` 新增：

```python
_CONTROLLERS = {
    "x1pro": "robot_bridge.robot.controllers.x1pro:X1ProController",
    "x1pro_master": "robot_bridge.robot.controllers.x1pro_master:X1ProMasterController",
    "x2robot_offline": "robot_bridge.robot.controllers.x2robot_offline:X2RobotOfflineController",
    "mock": "robot_bridge.robot.controllers.mock:MockRobotController",
}
```

## Controller 接口

### Base class 变更

```python
class RobotControllerBase:
    # 核心接口 (已有, 两个 controller 都实现)
    def get_obs(self, ...): ...
    def execute(self, actions, blocking=False): ...
    def is_idle(self): ...

    # 可选方法 (已有)
    def start_recording(self, ...): ...
    def stop_recording(self): ...
    def is_recording(self): ...
    def homing(self): ...

    # 新增可选方法
    def push_action(self, master_ts, action): ...
        """UDP 遥操: 推入单个 action, ts 为 master 发出时间。
        Slave controller 实现; master controller 不需要。"""

    def set_mode(self, mode: str): ...
        """通用模式切换, 字符串由 controller 自行解释。
        Master controller 实现 (teleop/end_pose/idle); slave controller 不需要。"""

    def start_state_push(self, addr, port, hz=100): ...
    def stop_state_push(self): ...
        """UDP 状态推送。
        Master controller 实现; slave controller 不需要。"""

    def handle_udp(self, packet: bytes, addr): ...
        """处理收到的 UDP 包。
        Slave controller 实现 (解码 → push_action); master controller 不需要。"""
```

### 关键：`execute` 在两个 controller 中语义不同，但接口相同

| Controller | `execute` 行为 | 用途 |
|-----------|---------------|------|
| X1ProController (slave) | 分配 ts，入 exec_queue，exec_worker tick-based 插值执行 | 自主策略执行 + 遥操 action 执行（通过 push_action） |
| X1ProMasterController (master) | 切 END_POSE 模式，TOPPRA 规划，200Hz 流式 set_end_pose | 接管对齐 |

接管对齐 = `master_server.execute(slave_pose, blocking=True)` — 不需要 `align_to_pose`。

## 实现计划

### Phase 1 — Master controller + TCP only

先用 TCP 跑通全流程，测延迟。

| 文件 | 说明 |
|------|------|
| `robot_bridge/robot/controllers/x1pro_master/__init__.py` | 导出 `X1ProMasterController` |
| `robot_bridge/robot/controllers/x1pro_master/controller.py` | 主 controller（stream + get_obs + execute/align + set_mode + state_push） |
| `robot_bridge/robot/controllers/x1pro_master/stream_worker.py` | master arm state stream 子进程 |
| `robot_bridge/robot/controllers/base.py` | 新增 `push_action`, `set_mode`, `start/stop_state_push`, `handle_udp` 可选方法 |
| `robot_bridge/robot/server.py` | 注册 controller; handler 改 dispatch 模式 |
| `configs/robot_controllers/x1pro_master.yaml` | 配置 |
| `scripts/tests/x1pro/x1pro_master_server.py` | 模块测试 |

复用 `x1pro/buffers.py` 和 `x1pro/helpers.py`（import from x1pro package）。

### Phase 2 — 统一 exec_worker + UDP transport

| 文件 | 说明 |
|------|------|
| `robot_bridge/robot/controllers/x1pro/buffers.py` | `append` 改用 `bisect.insort`; 新增 `last_at_or_before`, `first_strictly_after` |
| `robot_bridge/robot/controllers/x1pro/exec_worker.py` | event-driven → tick-based + 插值 |
| `robot_bridge/robot/controllers/x1pro/controller.py` | 实现 `push_action`; `DelayEstimator` |
| `robot_bridge/transport/udp.py` | `UDPServer` / `UDPClient` |
| `robot_bridge/robot/server.py` | UDP listener + `DualServer` |

### Phase 3 — Scheduler 接管逻辑

| 文件 | 说明 |
|------|------|
| `robot_bridge/scheduler/takeover.py` | 新 scheduler: 自主 ↔ 遥操模式切换 |
| `configs/scheduler/takeover.yaml` | 配置 |

## 配置

### `configs/robot_controllers/x1pro_master.yaml`

```yaml
controller: x1pro_master
params:
  sdk_url: x2://127.0.0.1:50051
  control_hz: 100.0
  ros2_container: ex001_master-debug-1
  align_rate_hz: 200.0
```

### `configs/robot_controllers/x1pro.yaml`

```yaml
controller: x1pro
params:
  sdk_url: x2://127.0.0.1:50051
  control_hz: 100.0
  buffer_delay_ms: 50     # jitter buffer 延迟 (DelayEstimator)
  delay_ema_alpha: 0.9999  # EMA 衰减系数
```

`udp_port` 是 server 级参数，和 `ws_port` 一样通过命令行传入，不放在 controller 的 `params` 里：

```bash
python scripts/run_robot_server.py \
    --config configs/robot_controllers/x1pro.yaml \
    --port 9946 \
    --udp-port 9947 \
    --overrides params.sdk_url=x2://127.0.0.1:50051
```

不传 `--udp-port` 则不开 UDP listener（Phase 1 TCP only 时不需要）。

## 待验证（均已解决）

1. **master arm pose 坐标系**：master `get_end_pose()` 和 slave `get_end_pose()` 是否同一坐标系？现有 scheduler 中 master_state 直接作为 action 发给 slave，应该一致，但需实测。——**已验证一致**，对齐/转发直接使用。
2. **SDK stream 在重力补偿模式下是否正常**：切换到 ROS2 mode 2 后，gRPC `get_end_pose_stream` 是否继续提供数据？——**正常**，teleop 推流即基于它。
3. **master gripper 范围**：slave gripper 是 [0, 4.5]，master 是否一致？——**不一致**：master 上报原始按钮行程 0-1，任务级映射 `slave = a×master + b`（默认 4.5/0，UI 可调）由 smp2smp takeover scheduler 在转发时应用。
4. **TOPPRA 对齐**：——**采用 TOPPRA + SLERP**（`x1pro_master/controller.py` `_move_arm_toppra`），toppra 不可用时退化为线性插值。
5. **TCP 延迟是否够用**：——teleop 状态流走 **UDP**（100Hz 推流），TCP 保留给 RPC。
6. **NAT 穿透**：仍仅支持 LAN 部署，跨公网场景未做（可行方案：UDP 打洞 + 中继兜底）。
