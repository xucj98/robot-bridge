# Robot Server 接口文档

> 与代码同步维护的 as-built 文档；最后核对：2026-07-19。

## 概述

Robot Server 运行在机器人设备上，提供观测采集和动作执行服务。客户端通过 WebSocket 发送命令 dict，服务端返回结果 dict。

- **地址**：`ws://<host>:<port>`（默认 `ws://0.0.0.0:9000`）
- **协议**：WebSocket，同步请求-响应
- **序列化**：msgpack，支持 numpy ndarray、bytes、str、int/float/bool、None、list、dict

## 通用接口

所有请求都带 `"cmd"` 字段。所有响应都带 `"status"` 字段（`"ok"` / `"error"`）。

**命令分发约定**：命令 `xxx` 由 controller 的 `handle_xxx(request)` 方法服务，
`handle_` 前缀就是全部的远程命令面——没有前缀的方法是进程内 API，永远不可远程
调用。基类为所有命令提供了包装（含 ndarray 编解码等 marshalling），controller
通常只实现普通方法。controller 未实现的可选能力（如 mock 不支持录制）返回
`{"status": "error", ...}`。唯一的 server 级命令是 `get_log`。

### `get_obs` — 获取观测

**请求**：

```python
{
    "cmd": "get_obs",
    "slave_state_ts": [offset, ...],    # 可选，时间戳偏移列表（秒）
    "master_state_ts": [offset, ...],   # 可选，时间戳偏移列表（秒）
    "image_ts": [offset, ...],          # 可选，时间戳偏移列表（秒）
    "phase_ts": [offset, ...],          # 可选，仅支持 phase 的 controller（如 x2robot_offline）
    "image_format": {...},              # 可选，图像 resize / 编码格式，见下
    "wait_condition": {"action_queue_remaining": N},  # 可选，等待条件
}
```

除 `cmd` 外的所有请求字段原样转发给 controller 的 `get_obs`，因此 controller
特有的扩展参数（如 `phase_ts`）不需要 server 支持；发给不支持该参数的
controller（或拼错参数名）会得到明确的错误响应，而不是被静默忽略。

所有 `*_ts` 参数都是**时间戳偏移列表**，相对于服务端所有相关 buffer 的最新公共时间戳（`latest_ts`）。偏移为负表示过去，为正表示未来。

- 如果某个 `*_ts` 参数省略（`None`），则响应中**不包含**对应字段。
- 如果提供了 `*_ts`，则返回对应字段，形状为 `(len(ts), ...)`。

**`wait_condition`**（可选）：如果提供，服务端在返回观测前阻塞等待条件满足。当前支持：

| 条件 | 含义 |
|------|------|
| `{"action_queue_remaining": N}` | 等待动作队列中位于**观测时基之后**（`ts > t0`，t0 = 最慢相关流的头部，即本次查询的 `latest_ts`）的 action 数 ≤ N 时返回 |

此机制使 scheduler 可以用单次原子请求完成"等待执行时机 + 获取观测"，避免分开轮询的时钟抖动。

条件**按观测时基而非墙钟**度量：观测时基被最慢的流（如 x1 的 face 相机，
滞后 ~100ms）拖在墙钟之后，若按墙钟数"还剩 N 步"，返回的观测从它自己的
t0 看其实还剩 N+滞后 步——名义 latency 被静默放大，且每个 chunk 的执行
时刻相对模型预测时刻整体后移一个滞后量。按 t0 度量后，返回的观测恰好有
N 个已知指令步在其 t0 之后，与训练时的 inpainting 几何严格一致。

**`image_format`**（可选）：控制返回图像的 resize 与编码：

```python
{
    "size": [H, W],              # 或 {"face_view": [H, W], ...} 按相机分别指定，
                                 # 未列出的相机不 resize；resize 为非等比拉伸
    "encoding": "jpeg",          # "jpeg" / "raw"（默认），jpeg 时 images 值为 list[bytes]
    "quality": 90,               # jpeg 质量 1-100
}
```

按相机的 `size` dict 用于复现训练管线：转 LeRobot 数据集时每路相机被非等比拉伸到
训练分辨率（如 16:9 的 face 拉到 320x240），scheduler 从 policy checkpoint metadata
的 `image_resolutions` 取得各相机训练分辨率后逐相机下发，openpi 输入变换再做保持
宽高比的 pad-resize 到 224，使推理像素与训练一致。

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
        "prompt": str,                 # 可选；x2robot_offline 在 key_state 配置了
                                       # prompt_relative_path 且 episode 有 prompt
                                       # 文件时返回当前 episode 的 prompt
        "obs_lag_ms": float,           # 诊断字段（x1pro / x1pro_master）：
                                       # 观测滞后 now - latest_ts（毫秒）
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

### `configure` — 运行时配置（scheduler 握手）

**请求**：

```python
{
    "cmd": "configure",
    "control_hz": float,        # 可选，执行/回放频率
    # 以下仅 x2robot_offline 支持：
    "key_state": dict,          # 可选，phase 标注 spec（来自 policy checkpoint metadata）
    "master_source": str,       # 可选，"dataset" / "last_infer"
    "phase_source": str,        # 可选，"dataset" / "last_infer"
}
```

**响应**：

```python
{"status": "ok", "applied": {...}}
```

scheduler 启动时下发部署级参数（如 `control_hz`、从 policy checkpoint metadata 取得的
`key_state` spec），避免在 controller 配置里重复维护。controller 未收到 configure 时使用
自身 config/默认值。x2robot_offline 要求 configure 在第一次 `get_obs`/`execute` 之前到达。

**x1pro 拒绝运行时修改 `control_hz`**：该值在启动时已固化进动作时间戳步长和
exec worker 进程，运行时只改一半会静默半生效，所以与当前值不同的 `control_hz`
直接返回 error（在 robot config 里配置）。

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

### `clear_actions` — 丢弃未执行的动作

**请求**：`{"cmd": "clear_actions"}`　　**响应**：`{"status": "ok", "dropped": int}`

只截断**未来**（`ts > now`）：已执行的历史保留——它既是
`get_obs(master_state_ts)` 喂给模型的动作历史，也是 exec worker 的插值锚点
（下一个动作从「上一次实际下发的位姿」平滑过渡，而不是跳变）。丢弃后机械臂
保持最后一个下发的目标位姿。

takeover scheduler 在**每次模式切换时对主从两臂都调用**：否则切换要等在途
chunk 跑完（100 Hz 下约 1 秒），而且只截从臂会让主臂把镜像的 chunk 跑完、
领先从臂，把无缝接管变成一次对齐移动。

x1pro 的 exec worker 在独立进程里持有自己的一份 buffer，所以截断以
`(cut_ts, None)` 标记走同一条队列下发——FIFO 顺序保证截断前入队但尚未 drain
的动作同样被丢弃。没有动作队列的 controller 返回 `dropped=0`。

### `set_action_source` — 声明动作来源（录制用）

**请求**：`{"cmd": "set_action_source", "source": str}`　　**响应**：`{"status": "ok", "source": str}`

`source` ∈ `idle` / `teleop` / `autonomous`（scheduler 的模式，任务语义由
scheduler 持有）。x1pro 把它发布为 ROS2 topic `/robot_bridge/action_source`
（`std_msgs/msg/String`），该 topic 在录制清单里，于是每个 episode 都带上逐帧
的来源信息（自主运行 / 人工接管），见
[data-collection-format.md](data-collection-format.md)。

发布器是 recorder 容器内的常驻进程，从 server 启动就以 2 Hz 心跳发布（`ros2
bag record --topics` 需要 topic 在录制开始时已存在；第一次切换之前的帧也要有
值），初值 `unknown`。纯遥测：失败只 log，不影响控制。不录制的 controller
忽略该命令。

### `homing` — 回零位（任务复位）

**请求**：`{"cmd": "homing"}`　　**响应**：`{"status": "ok"}`

阻塞执行回零。x1pro：张开夹爪 → 双臂回零位 → 闭合夹爪，随后清空动作队列
（任务复位语义——master 历史回落到实测 slave 位姿）；x1pro_master：读实测位姿
后经普通 chunk 路径执行限速直线轨迹到零位。

### `start_recording` — 开始录制

**请求**：

```python
{
    "cmd": "start_recording",
    "episode_name": str,     # 可选，episode 目录名（默认自动生成 episode_YYYYMMDD_HHMMSS）。
                             # 仅允许 \w（含 unicode）、@、-（单个路径分量，不允许 / . 空格）；
                             # takeover scheduler 传 <person>@<model-name>@YYYY_MM_DD_hh_mm_ss
    "record_dir": str,       # 可选，录制根目录（默认见 controller 配置）
}
```

**响应**：

```python
{"status": "ok", "episode_dir": str}
```

开始录制一个新 episode。x1pro 的实现是在 recorder 容器内启动
`ros2 bag record`（`docker exec ex001-recorder-1 ... ros2 bag record -o <dir>
--topics ...`），录制固定的 topic 清单（双臂末端位姿/关节、夹爪、头部、升降、
里程计、三路压缩图像、控制指令等，见 `X1ProController._RECORD_TOPICS`）。
录制独立于控制模式（遥操或推理），无需 scheduler 额外干预。

如果 controller 不支持录制（如 MockRobotController），返回错误。

### `stop_recording` — 停止录制

**请求**：

```python
{"cmd": "stop_recording"}
```

**响应**：

```python
{"status": "ok", "episode_dir": str, "duration": float, "archive": str | None}
```

停止录制。x1pro 通过第二个 `docker exec` 向容器内的 `ros2 bag record` 进程发
SIGINT，使其优雅退出并写出 `metadata.yaml`。返回 episode 目录和时长（秒）。
如果当前未在录制，返回 `episode_dir=None, duration=0.0, archive=None`。

落盘后在容器内把 episode 目录打包成 `<episode_dir>.tar` 并删除原目录，`archive`
返回 tar 路径。**打包完成才返回**，无超时——`docker exec` 不转发信号，杀掉客户端
不会终止容器内的 `tar`，超时只会上报一个与磁盘事实相反的失败。所以
`stop_recording` 的耗时随 episode 大小增长（几个 GB 的包，本地磁盘上通常几秒到
几十秒）。打包失败（非零退出）时 `archive=None` 且原目录保留，`stop_recording`
本身不报错——录制数据比打包重要。

录制产物是标准 ROS2 bag 目录（`.mcap`/`.db3` + `metadata.yaml`）打成的 tar；
转训练数据前需先 `tar -xf <episode>.tar` 解包，再按
`scripts/mcap_to_training.py` 与 [data-collection-format.md](data-collection-format.md) 处理。

### `is_recording` — 查询录制状态

**请求**：

```python
{"cmd": "is_recording"}
```

**响应**：

```python
{"status": "ok", "recording": bool}
```

### `get_log` — 查询最近日志

**请求**：`{"cmd": "get_log", "lines": 200}`

**响应**：`{"status": "ok", "lines": [str, ...]}`

返回进程内环形缓冲（最近 2000 行）中的最后 N 行格式化日志。policy server
支持同名命令。scheduler 的 control UI 通过此命令远程查看各 server 日志。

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
  # recorder: {output_dir: /home/xr/bagfiles/bags}  # 可选，录制根目录
```

`params.recorder.output_dir` 可选，指定 `start_recording` 的默认根目录
（默认 `/home/xr/bagfiles/bags`，为 recorder 容器内路径）。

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

**录制输出**：标准 ROS2 bag 目录（mcap + `metadata.yaml`）。录制的 topic 清单、
转训练格式（`<episode>.json` + 三路 MP4）的完整定义见
[data-collection-format.md](data-collection-format.md)。

> X1 Pro 的具体代码设计和验证结果见 [x1pro-server.md](../design/x1pro-server.md)。

### X1 (turtle2)

跑在机器人 docker 容器内、经 ROS1 话题直控（部署细节见
[x1.md](../tutorials/x1.md)）。对 scheduler 的接口与 X1 Pro 相同——`get_obs` /
`execute` / `is_idle` / `clear_actions` / `homing` 语义、`slave_state` /
`master_state` / 三路相机的格式与上表一致。差异：

```yaml
controller: x1                      # configs/robot_controllers/x1.yaml
params:
  control_hz: 60.0                  # 同原生 socket2ros 流水线（policy 20Hz → 插值因子 3）
  gripper_min: 0.0                  # 夹爪发布值裁剪范围（原生栈最大张开 4.0）
  gripper_max: 4.0
```

- 单进程多线程（无 SDK gRPC 流抢 GIL 的问题）；exec 线程按时间戳采样
  插值后发布 PosCmd，与 x1pro exec worker 同策略。
- **`/running_mode` 安全门**：参数 ≠ 1 时 exec 线程暂停发布（原生栈用它
  切遥操作/推理），避免与车上遥操作互相打架。
- `configure` 同样拒绝运行时改 `control_hz`。
- **不支持**：录制（`start_recording` 返回 error）、UDP 遥操作
  （`on_udp` 未实现，server 不开 UDP 监听）、`set_mode`。
- 启动前置：机器人须已在主系统 UI 切到从模式，否则等不到
  `/follow*_pos_back` 数据，10s 后报错退出。

### X1 Pro Master（主臂）

主臂设备上的 server（`configs/robot_controllers/x1pro_master.yaml`），供 takeover
scheduler 调用：`get_obs`（主臂位姿+夹爪）、`execute`（action chunk，时间戳分配
与从臂同算法，要求 end_pose 模式）、`clear_actions`（切换模式时截断未执行的
镜像 chunk）、`set_mode`（teleop 重力补偿 / end_pose / idle）、`start_state_push` /
`stop_state_push`（UDP 状态推送，teleop 链路）。

**夹爪单位约定**：master 上报的 gripper 一律是**原始按钮行程（0-1）**，不做
到从端夹爪单位的换算。任务级映射 `slave = a × master + b` 由 takeover
scheduler 在 relay 转发时应用（UI 可实时调整，见
[scheduler-control-ui.md](scheduler-control-ui.md)）。

### X2Robot Offline（数据集回放）

回放录制的数据集用于离线评估（配套 scheduler：`openpi_offline`）。`get_obs`
按 target 时间轴逐帧返回录制数据，`execute` 记录预测动作，episode 结束时生成
pred-vs-GT 对比图并更新 `metrics.json`（robot_mae / phase_mae / phase_accuracy）。

**帧率**：`control_hz`（经 `configure` 下发，= 训练 fps）定义回放时间轴；原始数据帧率
从每个 episode 的 json 读取，自动做 target→source 帧映射（与 openpi
`x2robot_offline_test.py` 相同算法）。未配置时按源帧率回放。

**phase**：配置了 `key_state` spec 后，按 episode 的标注（如 `anno/subtask_human.json`）
解析 phase 边界；无标注或标注非法的 episode 被跳过。`get_obs` 支持 `phase_ts`，
`execute` 的 `actions` 可带 `"phase": (N,)` 预测序列参与评估。

**虚拟执行队列**：`execute(blocking=True)` 立即执行整段（sync 模拟）；
`blocking=False` 时由下一次 `get_obs` 的 `wait_condition
{"action_queue_remaining": N}` 把队列消费到剩 N 条（async 模拟），剩余动作可作为
future master/phase 供给。

**上下文来源**（经 `configure` 下发）：`master_source` / `phase_source` 取
`"dataset"`（GT）或 `"last_infer"`（历史 = 已执行的预测、future = 待执行队列；
episode 开始时 master 用 GT 播种、phase 为 0），用于模拟真机上模型消费自身输出的
误差累积。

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
        "images": {<name>: list[bytes] | np.ndarray, ...},
        "slave_state": np.ndarray,   # (len(slave_state_ts), 14) float32
        "master_state": np.ndarray,  # (len(master_state_ts), 14) float32
        "phase": np.ndarray,         # (len(phase_ts),) float32，仅当请求且配置了 key_state
        "offline_dataset_status": str,  # "running" / "ep_init" / "dataset_done"
    }
}
```

> 当 `offline_dataset_status` 为 `"dataset_done"` 时，`obs` 中除该字段外无其他数据。

**`execute` 请求**：同 X1 Pro，另支持可选 `"phase": (N,)`。

## Table-1000 controller

`controller: table1000` 在安装了 Table-1000 的环境中加载 000010 和 X1Pro。仿真进程沿用 robot server 的 WebSocket 接口。它使用 `get_obs`、`execute`、`clear_actions`、`is_idle`、`homing` 和 `configure` 的通用参数。

- `slave_state` 和 `master_state` 均为 `float32 [N,14]`。按左臂、右臂拼接，每臂为 XYZ 米、SciPy 外禀 XYZ 欧拉角弧度、夹爪电机弧度。每侧位姿为当前 `arm_link6` 相对该侧的零位 `arm_link6`。观测取实测位姿和夹爪，master 取带模拟时间戳的目标。
- `execute.actions.arms` 使用同一 14 维布局的绝对目标。驱动用 Isaac Lab 差分 IK。夹爪目标按每指 0.00852694 m/rad 换算，再限制到资产定义的仿真开口范围。X1Pro 的范围是 0–0.0975 m，满开约 5.717 rad。实测读数按相同比例换算。底盘、升降和头保持在复位位置。
- 三路相机为 `face_view`（1280×720）、`left_wrist_view` 和 `right_wrist_view`（各 640×480）。图像按请求渲染并进入时间戳历史。带负偏移的图像查询取最近的已采集帧。RGB、逐相机 resize 和 JPEG 沿用通用接口。
- `configure.control_hz` 需在本次仿真服务的第一个 episode 前设置，默认 100 Hz。物理步长 4 ms，动作在首个到达其时间戳的物理步生效。`get_obs(wait_condition=...)` 先推进旧队列到指定剩余条数。`execute` 收到新 chunk 后推进重叠窗口内剩余的旧动作，再把新 chunk 接到旧队尾。初次推理及 `latency_step=0` 时，推理阶段耗费零个物理步。仿真按这些 RPC 推进，单独读取状态或轮询 `is_idle` 不推进队列。阻塞 `execute` 会运行至队列耗尽或 episode 终止。

评测入口使用两个附加 RPC。它们只面向本次评测的单一调度器和运行者。

| `cmd` | 请求字段 | 成功响应 |
| --- | --- | --- |
| `reset_episode` | `seed`，可选 `layout`、`drawer_order`（0–4）、`timeout_s` 和 server 可写的 `video` 路径 | `status: ok` |
| `episode_result` | 无 | `result` 为运行中的 `null`，或终态判分、仿真步数、机器人固定部位漂移和视频路径 |

复用 Table-1000 的场景初态采样与静置检查。终态使用专家 0000–0004 的分配顺序和 `Closed`、`Enclosed` 谓词，在 25 Hz 视频时间点及超时步判分。详细运行步骤见 [Table-1000 rollout 手册](../tutorials/table1000.md)。
