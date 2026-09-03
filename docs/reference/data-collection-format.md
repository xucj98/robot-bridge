# 数据采集格式与转换逻辑

> Part 1 与代码同步维护；最后核对：2026-07-19。

本文档分两部分：

- **Part 1（权威）**：robot-bridge 自己的录制 + 转换 pipeline 实际产出的格式，即 `scripts/mcap_to_training.py` 的输出。训练数据以此为准。
- **Part 2（历史参考）**：厂商 `data_parse_ros2.py`（pyarmor 混淆）的输出格式，通过逆向工程确认，**仅作对照**。robot-bridge 的格式在若干处有意偏离厂商格式，见 Part 2 末尾的差异对照表。

---

## Part 1 — robot-bridge 实际格式（权威）

### 数据链路

```
ROS2 topic
  → ros2 bag record（mcap，controller.start_recording）
  → <episode>.tar + <episode>.json（stop_recording 打包并写清单，原目录删除）
  → tar -xf <episode>.tar（转换前解包）
  → scripts/mcap_to_training.py（时间对齐 + 格式转换）
  → <episode>.json + {face,left,right}Img.mp4
```

### 录制（Recorder）

`robot_bridge/robot/controllers/x1pro/controller.py` 的 `start_recording()` 在容器 `ex001-recorder-1` 内执行 `ros2 bag record`（mcap 格式），默认输出目录 `/home/xr/bagfiles/bags/<episode_name>`。OpenPI scheduler 在用户开始录制时冻结当前选中的子任务 prompt 并随请求下发。`stop_recording()` 向容器内的 `ros2 bag record` 进程发 SIGINT 优雅结束，保证 `metadata.yaml` 完整写出，随后在容器内把 episode 目录打成 `<episode>.tar`（无压缩）并删除原目录，最后在 tar 旁原子生成同名 `<episode>.json`。tar 和 JSON 路径分别通过响应的 `archive`、`metadata_path` 字段返回。打包失败时保留原目录、`archive=None`；JSON 写入失败不影响已完成的 tar。

录制侧 JSON 是文件清单，不是 tar 内 ROS `metadata.yaml`，字段为：

```json
{
  "bag_name": "<episode>",
  "topic_name": "<开始录制时的 prompt>",
  "prompt": "<开始录制时的 prompt>",
  "file_md5": "<tar md5>",
  "duration": "<四舍五入后的录制秒数>",
  "file_size": "<tar 字节数>",
  "bag_path": "<tar 绝对路径>"
}
```

prompt 只在开始录制时采样一次；录制期间在控制台切换子任务不会改写该 JSON。

录制的 17 个 topic（`_RECORD_TOPICS`，权威列表以 controller.py 为准）：

状态类（始终有数据）：

```
/left_arm/end_pose                              /right_arm/end_pose
/left_arm/joint_states                          /right_arm/joint_states
/left_gripper/joint_states                      /right_gripper/joint_states
/head/joint_states                              /lift/joint_states
/odom
/camera_head_front/color/image_raw/compressed
/camera1/usb_cam1/image_raw/image_compressed
/camera3/usb_cam3/image_raw/image_compressed
```

主臂命令类（仅在运动期间有消息）：

```
/left_arm_cartesian_controller/pose_cmd         /right_arm_cartesian_controller/pose_cmd
/left_gripper_controller/commands               /right_gripper_controller/commands
```

动作来源（robot-bridge 自己发布的遥测）：

```
/robot_bridge/action_source
```

注意：厂商格式使用的 `/master_*_arm/end_pose`、`/master_*_gripper/joint_states` 等主臂状态 topic **未录制**，master 数据改由上述命令 topic 派生（见下）。

### 动作来源（`/robot_bridge/action_source`）

`std_msgs/msg/String`，取值 `idle` / `teleop` / `autonomous` / `unknown`。由从臂
robot server 在 recorder 容器内的常驻 rclpy 进程发布（`source_publisher.py`）：
2 Hz 心跳 + 变更时立即发布，从 server 启动就在跑（`ros2 bag record --topics`
需要 topic 在录制开始时已存在）。值由 takeover scheduler 在每次模式切换时下发
（`set_action_source`），初值 `unknown`。

**切换边界是准的**：scheduler 切换模式时会同时对主从两臂
`clear_actions`，丢弃在途 chunk，所以「声明的来源」和「机械臂实际听谁的」在同
一时刻改变，误差是 UDP/TCP 往返的量级（毫秒），而不是一个 chunk（约 1 秒）。
唯一的模糊来自 teleop 包带 jitter buffer 延时入队，与前一段的插值过渡重叠几十
毫秒——物理上限。

### 转换（scripts/mcap_to_training.py）

```
python scripts/mcap_to_training.py --input <mcap 文件或目录> --output-dir <输出目录> [--fps 30] [--crf 23] [--gop 20]
```

每个 mcap 输出到 `<output-dir>/<mcap 文件名去扩展名>/`，内含 `<episode>.json`、`faceImg.mp4`、`leftImg.mp4`、`rightImg.mp4`。

#### 时间对齐

- **主时钟**：head camera (`/camera_head_front/color/image_raw/compressed`) 的 **header stamp**
- **帧数**：JSON 帧数 = head camera 消息数 = 各 MP4 帧数（1:1 对齐）
- **各 topic 对齐**：以 **mcap publish_time** 做 nearest-neighbor 匹配（非 header stamp，因为 `pose_cmd` 等命令 topic 的 header stamp 可能为 0；非插值）
- **`action_source` 例外**：阶跃信号，取「≤ 帧时间的最后一条」（`find_last_at_or_before`）。用 nearest-neighbor 会让切换点提前半个心跳（0.25s）生效

#### JSON 顶层字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | string | episode 名称（= mcap 文件名去扩展名，与输出目录名一致） |
| `parse_version` | string | `robot-bridge-v260630` |
| `total` | int | 总帧数（= `len(data)`） |
| `fps` | float | 转换参数 `--fps`（默认 30），与 MP4 编码帧率一致 |
| `data` | list | 逐帧数据数组 |

#### 每帧字段（`data[i]`）

| 字段 | 维度 | 来源 | 说明 |
|------|------|------|------|
| `timestamp` | 标量 | head camera header stamp | 该帧的绝对时间（秒） |
| `follow_{left\|right}_position` | 3 | `/{side}_arm/end_pose` | `pose.position` (xyz) |
| `follow_{left\|right}_rotation` | 3 | 同上 | quaternion → euler intrinsic `xyz` |
| `follow_{left\|right}_joint_position` | 7 | `/{side}_arm/joint_states` + `/{side}_gripper/joint_states` | arm position(6) + gripper position(1) |
| `follow_{left\|right}_joint_velocity` | 7 | 同上 | arm velocity(6) + gripper velocity(1) |
| `follow_{left\|right}_joint_effort` | 7 | 同上 | arm effort(6) + gripper effort(1) |
| `follow_{left\|right}_gripper` | 标量 | `/{side}_gripper/joint_states` | `position[0]` |
| `master_{left\|right}_position` | 3 | `/{side}_arm_cartesian_controller/pose_cmd` | 命令位姿；topic 无消息时为全零 |
| `master_{left\|right}_rotation` | 3 | 同上 | quaternion → euler `xyz`；无消息时全零 |
| `master_{left\|right}_gripper` | 标量 | `/{side}_gripper_controller/commands` | Float64MultiArray `data[0]`；无消息时 0.0 |
| `master_{left\|right}_joint_position` | 7 | — | **硬编码全零**（命令 topic 中无主臂关节数据） |
| `master_{left\|right}_joint_velocity` | 7 | — | 硬编码全零 |
| `master_{left\|right}_joint_effort` | 7 | — | 硬编码全零 |
| `head_rotation` | 2 | `/head/joint_states` | `position`（pitch, yaw） |
| `head_pitch` | 3 | 同上 | `[position[0], velocity[0], effort[0]]` |
| `head_yaw` | 3 | 同上 | `[position[1], velocity[1], effort[1]]` |
| `lifting_mechanism_position` | 标量 | `/lift/joint_states` | `position[0]` |
| `car_pose_odom_position` | 3 | `/odom` | `pose.position` (xyz) |
| `car_pose_odom_rotation` | 3 | 同上 | quaternion → euler `xyz` |
| `velocity_decomposed_odom` | 3 | 同上 | `[twist.linear.x, twist.linear.y, twist.angular.z]` |
| `car_pose_odom` | 3 | `/odom` 派生 | `[Δpos.x, Δpos.y, Δyaw]`，相对**第一帧** |
| `action_source` | string | `/robot_bridge/action_source` | `autonomous` / `teleop` / `idle`；该 topic 无消息（旧包）或首条心跳之前为 `unknown` |

缺失数据的默认值：对应 topic 完全无消息时，joint 类字段填零向量、标量填 0.0；follow 的 `position`/`rotation` 字段直接缺省（不写入该帧）。**无 `car_pose_odom_smooth` 字段**。

master 相关字段的语义提示：`pose_cmd` / `gripper_controller/commands` 只在遥操作运动期间发布。静止时段这些字段是「最近一次命令」的 nearest-neighbor 值；整个 episode 都无命令消息时为全零。

#### 图像

| 输出文件 | ROS topic |
|---------|-----------|
| `faceImg.mp4` | `/camera_head_front/color/image_raw/compressed`（主时钟） |
| `leftImg.mp4` | `/camera1/usb_cam1/image_raw/image_compressed` |
| `rightImg.mp4` | `/camera3/usb_cam3/image_raw/image_compressed` |

JPEG bytes 直接送入 ffmpeg（mjpeg pipe → libx264, yuv420p），保留原始分辨率，帧率 = `--fps`（默认 30，即实际采集帧率，不像厂商硬编码 20）。左右腕相机按 head camera 时间戳 nearest-neighbor 取帧，与 JSON 帧 1:1。

---

## Part 2 — 厂商 data_parse_ros2.py 格式（历史参考，仅作对照）

厂商用 `data_parse_ros2.py` 将 rosbag2 录制的 `.mcap.zstd` 转换为 `.json` + `.mp4`。以下为逆向工程结论（验证脚本 `scripts/bench/data_parse.py`：5 个 episode 各 50 帧字段级对比 + 1 个 episode 全帧 1149 帧对比）。

### 顶层字段

`name`、`parse_version`（如 `v251209.02`）、`total`、`smooth`（1=启用，作用未确认）、`valid`、`vague_result`（未确认）、`action_topic`（其中 `/xy_odom` 实际对应 `/odom`）、`first_frame`（`{"left": int, "right": int}`，未确认）。无 `fps`，每帧无时间戳。

### 字段命名与来源

- 时间对齐策略与 Part 1 相同：head camera header stamp 为主时钟，其余 topic 按 publish_time nearest-neighbor。
- 关节字段命名为 `*_joint_pos` / `*_joint_dev` / `*_joint_cur`（= position / velocity / effort 的自定义重命名），同样是 arm(6) + gripper(1) 拼 7 维。
- master 数据来自**主臂真实状态 topic**：`/master_{left|right}_arm/end_pose`、`/master_{left|right}_arm/joint_states`、`/master_{left|right}_gripper/joint_states`，master joint 为真实值。
- euler 转换同为 intrinsic `xyz`；head / lift / odom 字段与 Part 1 同名同义。
- 另有 `car_pose_odom_smooth`（`car_pose_odom` 的平滑版本，算法未确认）。

### MP4 帧率问题

Camera 实际采集 30 Hz，但厂商 MP4 硬编码标记 **20 fps**，播放慢放 1.5 倍（示例 episode：1149 帧 / 38.68s = 29.7 Hz，MP4 时长却是 57.45s）。JSON 帧与 MP4 帧仍 1:1，数据无丢失；20 fps 恰好等于 policy_hz，可能是有意设计。robot-bridge 转换按实际帧率标记（`--fps`，默认 30）。

### 验证结论摘要

- `*_position`、`*_rotation`、`*_joint_pos`、`*_gripper`、head/lift/odom 各字段：与逆向复现完全匹配（MSE ≈ 0）。
- `*_joint_dev` / `*_joint_cur`：前 50 帧偏差微小（max_err < 0.03），但全 episode 在快速运动段偏差可达 0.85 / 1.85。厂商确认 `dev`/`cur` 只是 `velocity`/`effort` 的 remap，但 position 全对而 velocity/effort 对不上，说明其对 velocity/effort 使用了不同的时间取值或平滑，具体算法未确认。
- `car_pose_odom_smooth`：未验证。

### 差异对照：robot-bridge vs 厂商

| 项目 | robot-bridge（Part 1，权威） | 厂商 data_parse_ros2.py |
|------|------------------------------|------------------------|
| 关节字段名 | `*_joint_position` / `*_joint_velocity` / `*_joint_effort` | `*_joint_pos` / `*_joint_dev` / `*_joint_cur` |
| master 数据来源 | 命令 topic：`pose_cmd` + `gripper_controller/commands`（主臂状态 topic 未录制） | 主臂真实状态 topic：`/master_*_arm/end_pose` 等 |
| master joint 数据 | 硬编码全零占位 | 真实关节数据 |
| 动作来源 | 逐帧 `action_source`（录 `/robot_bridge/action_source`） | 无 |
| 每帧 `timestamp` | 有（head camera header stamp） | 无 |
| 顶层字段 | `name` / `parse_version` / `total` / `fps` / `data` | 无 `fps`；另有 `smooth` / `valid` / `vague_result` / `action_topic` / `first_frame` |
| `car_pose_odom_smooth` | 无 | 有（算法未确认） |
| MP4 fps 标记 | `--fps`，默认 30（实际采集帧率） | 硬编码 20（慢放 1.5 倍） |
| `parse_version` | `robot-bridge-v260630` | `v251209.02` 等 |
