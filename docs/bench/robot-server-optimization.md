# Robot Server 性能优化

> **历史报告**：测于 2026-06 下旬、多进程重构（2026-07-01, acd3460）之前的
> **单进程**架构。文中的线程清单（含 gripper matcher 6 线程）、CPU 占比、
> `pidstat -p 单PID` 测法均不适用于现在的三进程实现（见
> [design/x1pro-server.md](../design/x1pro-server.md)）。仍然有效的产物：
> 按需解码（优化 1）、list+bisect 的 TimestampedBuffer（优化 2）、2ms 轮询
> （优化 3 的目标，机制已由 exec 进程 tick 循环延续）。

## 问题背景

在 async 调度模式下 (latency_step=4, 阈值 20 步 = 200ms), 偶尔出现
`Action queue drained` 警告, 意味着 action 队列在下一轮 execute 到达前就空了。

async 模式下, 从 `wait_condition` 结束到下一轮 execute 入队的环路时间:

```
process on robot + obs (robot to scheduler) + infer + execute (scheduler to robot)
```

缓冲 = latency_step × factor / control_hz = 4 × 5 / 100 = 200ms

偶尔环路超过 200ms 导致 drained。

## 优化前的基线数据

### 500 次 bench

```
mode                   mean   median   stdev    min     max     p95     p99
no image               6.36    5.92    2.25    3.57   27.32    9.93   13.91
raw, native res      185.62  177.91   42.82  132.87  554.46  236.44  401.87
jpeg, native res      31.81   28.82   19.85   17.67  262.30   45.21  100.60
raw, 224x224          34.06   32.23    9.53   22.09  100.64   46.63   81.72
jpeg, 224x224         24.96   21.67   18.92   13.71  238.32   40.02  147.88
(all values in ms)
```

### CPU 占用 (pidstat)

```
主进程: usr 126% + sys 54% = 180% (三次测量: 177%, 177%, 180%)
```

### 线程级 CPU 分布

#### 优化前 (eager decode, 总计 180%)

优化前没有 TID→名称映射日志, 以下基于按需解码后的确认映射 + 优化前 pidstat
线程级数据推测 (eager decode 版本, image stream 线程多出 ~10%×3 的解码开销):

```
线程名（推测）           %CPU    说明
────────────────────  ──────   ─────────────────────────
pose_l                  ~9%    四元数→欧拉角转换
  (SDK gRPC client)    ~13%    SDK 内部接收 pose_l 流
pose_r                 ~10%    四元数→欧拉角转换
  (SDK gRPC client)    ~13%    SDK 内部接收 pose_r 流
gripper (6 线程)       ~15%    时间戳提取 + FIFO 匹配
  (SDK gRPC client)     ~8%    SDK 内部接收 gripper 流
image_face             ~10%    JPEG decode (每帧)
image_left             ~10%    JPEG decode
image_right            ~10%    JPEG decode
exec                    ~2%    空闲轮询 (1ms, 每次 list() 拷贝)
WebSocket handler      ~20%    get_obs: resize+encode
SDK gRPC/event         ~18%    SDK 内部
其他 SDK 线程          ~12%
────────────────────  ──────
总计                   ~180%
```

关键发现: image stream 线程每秒解码 90 帧全分辨率 JPEG (3 相机 × 30Hz),
但 get_obs 只查询 ~1.4 帧/秒, 98% 的解码结果被丢弃。

注: 各表线程 CPU 之和与总计有 ~10-15% 差距, 来自未列出的 SDK 内部线程、
舍入误差和 pidstat 采样窗口差异。

#### 按需解码后 (old buffer + on-demand decode, 100 iter, 确认 TID 映射, 总计 121%)

通过 `threading.get_native_id()` 日志 + pidstat 对比获得:

```
线程名                 %CPU    说明
────────────────────  ──────   ─────────────────────────
pose_l                  9.2%   四元数→欧拉角转换
  (SDK gRPC client)    13.3%   SDK 内部接收 pose_l 流
pose_r                 10.4%   四元数→欧拉角转换
  (SDK gRPC client)    13.5%   SDK 内部接收 pose_r 流
gripper_l_pose_ts       2.7%   时间戳提取
gripper_l_raw           2.6%   position 提取
gripper_l_matcher       1.7%   FIFO 匹配
  (SDK gRPC client)     8.0%   SDK 内部接收 gripper 流
gripper_r_pose_ts       3.2%
gripper_r_raw           2.7%
gripper_r_matcher       1.9%
image_face              0.3%   存 bytes, 几乎不耗 CPU
image_left              0.3%
image_right             0.3%
exec                    2.3%   空闲轮询 (1ms)
WebSocket handler      18.6%   get_obs: decode+resize+encode
SDK gRPC/event (14线程) ~18%
────────────────────  ──────
总计                   121%
```

对比优化前: image stream 从 ~30% (3×10%) 降到 ~1% (3×0.3%),
WebSocket handler 从 ~20% (resize+encode) 变为 ~19% (decode+resize+encode, 多了 decode 但少了 list() 拷贝)。

#### 全部优化后 (list buffer + on-demand decode + 2ms 轮询, 500 iter, 推测映射, 总计 106%)

TID 模式与按需解码后一致, 通过对比推断线程名:

```
线程名（推测）            %CPU    说明
────────────────────  ──────   ─────────────────────────
pose_l                  9.7%
  (SDK gRPC client)    13.1%
pose_r                 10.4%
  (SDK gRPC client)    13.9%
gripper_l_pose_ts       2.8%
gripper_l_raw           2.7%
gripper_l_matcher       1.9%
  (SDK gRPC client)     7.9%
gripper_r_pose_ts       3.0%
gripper_r_raw           2.5%
gripper_r_matcher       1.9%
image_face              0.3%
image_left              0.3%
image_right             0.3%
exec                    1.4%   轮询 2ms + 无 list() 拷贝
WebSocket handler      11.6%  无 list() 拷贝
SDK gRPC/event         ~10%
────────────────────  ──────
总计                   106%
```

对比按需解码后: exec 从 2.3% 降到 1.4% (轮询减半 + 无拷贝),
WebSocket handler 从 18.6% 降到 11.6% (get_obs 查询无 list() 拷贝),
SDK gRPC/event 从 ~18% 降到 ~10%。

## 已完成的优化

### 1. 图像按需解码

**改动**: `_image_stream_worker` 不再每帧 decode, 直接存储原始 JPEG bytes。
`get_obs` 查询时再 decode + resize + encode。

**文件**: `robot_bridge/robot/controllers/x1pro.py`

- `_image_stream_worker`: `buffer.append(ts, bytes(msg.data))` 替代 `buffer.append(ts, _decode_image(msg))`
- `get_obs`: 查询后调用 `_decode_jpeg_bytes(img_bytes)` 解码
- `_decode_image` (取 img_msg) → `_decode_jpeg_bytes` (取 bytes)

**效果**:
- image stream 线程 CPU 从 ~10%×3 降到 ~0.3%×3 (几乎免费)
- 总 CPU 从 180% 降到 ~122% (-32%)
- get_obs median 从 21.67ms 涨到 ~38ms (decode 从后台提前解码改为按需解码,
  总工作量不变, 只是执行时机变更, 图像时效性反而更好)

### 2. TimestampedBuffer 改用 list + bisect lo

**改动**: 内部存储从 `deque(maxlen=)` 改为 `list` + 懒截断。
查询时用 bisect 的 `lo` 参数限定在最后 maxlen 条内, 不需要 `list()` 全量拷贝。

**文件**: `robot_bridge/robot/controllers/x1pro.py` — `TimestampedBuffer` 类

- `deque(maxlen=)` → `list` + `_trim()` (超过 2×maxlen 时截断)
- `lookup_nearest` / `first_after` / `count_after`: `bisect(a, x, lo=valid_lo, hi=n)` 替代 `list(deque)` + `bisect`
- `_valid_lo()`: `max(0, len - maxlen)`, 确保查询只能看到最后 maxlen 条
- append O(1) 摊还, query O(log n) 零拷贝零分配

**测试**: `tests/robot/controllers/test_x1pro.py`
- 10 个边界用例 (空 buffer, 精确匹配, 等距, 边界, 重复时间戳, 溢出等)
- 3 个差分测试 (与 deque 参考实现对比, 共 23000 次随机操作)
- 差分测试不使用任何内部方法, 仅通过公开 API 验证行为一致性

**效果**: bench 延迟无明显变化 (buffer 查询本身只占 ~0.1ms),
但 exec 线程后台轮询 `first_after` 不再每次拷贝 2000 元素, CPU 进一步降低。

### 3. 降低轮询频率

**改动**: 空闲轮询间隔从 0.5ms/1ms 统一改为 2ms (500Hz)。

**文件**: `robot_bridge/robot/controllers/x1pro.py`

- `_wait`: `time.sleep(0.0005)` → `time.sleep(0.002)` (2000Hz → 500Hz)
- `_exec_thread` 空闲: `time.sleep(0.001)` → `time.sleep(0.002)` (1000Hz → 500Hz)
- `execute(blocking=True)`: `time.sleep(0.001)` → `time.sleep(0.002)`

**说明**: `_wait` 等的是时间流逝 (exec 线程消费 action), 不是等新 action 进来,
因此不能用 Condition 通知替代轮询。500Hz (2ms) 在 100Hz 控制频率下足够精确。

## 优化后的数据

### 500 次 bench (jpeg 224×224)

```
mode                   mean   median   stdev    min     max     p95     p99
no image               6.96    6.44    2.65    3.62   32.30   11.40   17.11
raw, native res      213.28  207.72   34.11  155.07  514.05  259.11  380.28
jpeg, native res      46.79   45.07   10.33   25.59  111.92   66.39   90.42
raw, 224x224          52.95   48.33   19.52   33.65  188.70   95.26  148.05
jpeg, 224x224         40.60   37.78   15.53   24.18  191.48   56.78  129.49
(all values in ms)
```

### CPU 占用 (pidstat)

```
主进程: usr 79% + sys 27% = 106%
```

### 优化前后对比

```
                        CPU          jpeg 224 median   p95    p99
─────────────────────  ─────────     ───────────────   ─────  ─────
优化前 (deque+copy+decode) 180%          21.67          40.02  147.88
优化后 (list+lo+ondemand+2ms) 106%       37.78          56.78  129.49
```

- **CPU 降低 41%** (180% → 106%), 主要来自按需解码 (-33%) + buffer 无拷贝 + 轮询降频
- **get_obs median 增加 16ms** (21.67 → 37.78), 因为 decode 从后台提前解码改为按需解码,
  总工作量不变 (decode+resize+encode), 只是执行时机变更, 图像时效性反而更好
  (拿到的是最新原始帧, 而非几毫秒前解码完的帧)
- p99 略降, 但 WiFi 尾部延迟仍是主要因素



## 测试方法

```bash
# bench
.venv/bin/python scripts/bench/image_transport/bench_get_obs.py \
    --robot-url ws://x1pro.example.org:9946 --iterations 500

# CPU 监控 (注意: 用 ps 找 Python 进程, 不要用 pgrep -f 会匹配到 bash 包装进程)
ssh xr@x1pro.example.org 'pidstat -p $(pgrep -x python3) -t 1 120'

# 单元测试
.venv/bin/pytest tests/ -v
```
