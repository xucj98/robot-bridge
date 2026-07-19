# 数据采集格式与转换逻辑

## 背景

X1 Pro 机器人使用 `data_parse_ros2.py`（pyarmor 混淆）将 ROS2 bag 录制的 `.mcap.zstd` 文件转换为训练用的 `.json` + `.mp4` 数据。本文档记录了通过逆向工程确认的完整转换逻辑，供 robot-bridge recorder 实现参考。

验证脚本：`scripts/bench/data_parse.py`，对 5 个 episode 各 50 帧进行了字段级对比验证，对 1 个 episode 做了全帧（1149 帧）对比。

## 数据链路

```
ROS2 topic (sensor_msgs/JointState, geometry_msgs/PoseStamped, nav_msgs/Odometry, ...)
  ├─ mcap.zstd (rosbag2 录制)
  │     → data_parse_ros2.py (时间对齐 + 格式转换)
  │     → episode.json + {face,left,right}Img.mp4
  │
  └─ x2robot SDK (gRPC stream, 订阅同样的 topic)
        → robot-bridge controller
```

SDK 和 mcap 录制消费的是同一批 ROS2 topic。SDK 通过 gRPC 订阅 topic，mcap 通过 rosbag2 订阅 topic，两者的数据源一致（此为假设，未做 SDK 实时数据与 mcap 的逐帧对比验证）。

## JSON 顶层元数据

JSON 文件除 `data` 数组外，还有以下顶层字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | string | episode 名称（与目录名一致） |
| `parse_version` | string | 解析脚本版本（如 `v251209.02`） |
| `total` | int | 总帧数（= `len(data)`） |
| `smooth` | int | 平滑标志（1=启用，具体作用未确认） |
| `valid` | bool | 数据有效性标志 |
| `vague_result` | int | 含义未确认 |
| `action_topic` | list[string] | 参与转换的 ROS topic 列表。注意：其中 `/xy_odom` 在 mcap 中实际对应 `/odom` |
| `first_frame` | dict | `{"left": int, "right": int}`，含义未确认（可能是帧偏移或字节偏移） |

## 时间对齐策略

- **主时钟**：head camera (`/camera_head_front/color/image_raw/compressed`) 的 **header stamp**（非 publish time）
- **帧数**：JSON 帧数 = head camera 消息数（如 2791 帧 = 2791 条 camera 消息）
- **各 topic 对齐**：使用 **mcap publish_time**（非 header stamp，因为部分 topic 如 `/master_right_arm/end_pose` 的 header stamp 为 0）做 nearest-neighbor 匹配
- **对齐方式**：nearest-neighbor（非插值）

## 字段映射

### 末端位姿 (end_pose)

| JSON 字段 | ROS topic | 转换 |
|-----------|-----------|------|
| `{follow\|master}_{left\|right}_position` | `/{prefix}{arm}_arm/end_pose` | `pose.position` (xyz)，直接取 |
| `{follow\|master}_{left\|right}_rotation` | 同上 | `pose.orientation` (quaternion xyzw) → euler **`xyz`（intrinsic）** |

4 个 topic：`/left_arm/end_pose`、`/right_arm/end_pose`、`/master_left_arm/end_pose`、`/master_right_arm/end_pose`

### 关节状态 (joint_states)

| JSON 字段 | ROS topic | 转换 |
|-----------|-----------|------|
| `{follow\|master}_{left\|right}_joint_pos` | `/{prefix}{arm}_arm/joint_states` + `/{prefix}{arm}_gripper/joint_states` | arm position(6) + gripper position(1) = **7 维** |
| `{follow\|master}_{left\|right}_joint_dev` | 同上 | arm velocity(6) + gripper velocity(1) = 7 维 |
| `{follow\|master}_{left\|right}_joint_cur` | 同上 | arm effort(6) + gripper effort(1) = 7 维 |
| `{follow\|master}_{left\|right}_gripper` | `/{prefix}{arm}_gripper/joint_states` | `position[0]`，单值 |

**命名映射**：
- `pos` = `position`（关节角度，弧度）
- `dev` = `velocity`（关节角速度，rad/s）
- `cur` = `effort`（关节电流/力矩）

注意：`dev` 和 `cur` 是 `data_parse_ros2.py` 的自定义命名，SDK/ROS 原生字段名为 `velocity` 和 `effort`。两者对应同一数据源，但 `data_parse_ros2.py` 对 `dev`/`cur` 的时间对齐方式与 `pos` 不同（见下方验证结果中的偏差说明），非纯粹重命名。

gripper topic 命名规则：
- follow (从臂)：`/{arm}_gripper/joint_states`
- master (主臂)：`/master_{arm}_gripper/joint_states`

### 头部 (head)

| JSON 字段 | ROS topic | 转换 |
|-----------|-----------|------|
| `head_rotation` | `/head/joint_states` | `position`（2 维：pitch, yaw） |
| `head_pitch` | 同上 | `[position[0], velocity[0], effort[0]]`（3 维） |
| `head_yaw` | 同上 | `[position[1], velocity[1], effort[1]]`（3 维） |

关节名：`head_pitch_joint`、`head_yaw_joint`

### 升降机构 (lift)

| JSON 字段 | ROS topic | 转换 |
|-----------|-----------|------|
| `lifting_mechanism_position` | `/lift/joint_states` | `position[0]`，单值 |

关节名：`lift_joint`

### 底盘里程计 (odom)

| JSON 字段 | ROS topic | 转换 |
|-----------|-----------|------|
| `car_pose_odom_position` | `/odom` | `pose.position` (xyz) |
| `car_pose_odom_rotation` | 同上 | `pose.orientation` (quaternion) → euler `xyz` |
| `velocity_decomposed_odom` | 同上 | `[twist.linear.x, twist.linear.y, twist.angular.z]` |
| `car_pose_odom` | `/odom` 派生 | `[Δpos.x, Δpos.y, Δyaw]`（相对第一帧的位移），可从 `/odom` 推导 |
| `car_pose_odom_smooth` | - | `car_pose_odom` 的平滑版本，具体平滑算法未确认 |

### 图像

| 输出文件 | ROS topic | 格式 |
|---------|-----------|------|
| `faceImg.mp4` | `/camera_head_front/color/image_raw/compressed` | H264 MP4 |
| `leftImg.mp4` | `/camera1/usb_cam1/image_raw/image_compressed` | H264 MP4 |
| `rightImg.mp4` | `/camera3/usb_cam3/image_raw/image_compressed` | H264 MP4 |

图像按 head camera 时间戳对齐后编码为 MP4。

### MP4 帧率问题（重要发现）

Camera 实际采集为 **30 Hz**，但 `data_parse_ros2.py` 将 MP4 固定标记为 **20 fps**，导致视频慢放：

| 指标 | 实际值 | MP4 标记值 |
|------|--------|-----------|
| Camera 采集频率 | 30 Hz | - |
| JSON 帧数 | = camera 消息数 | - |
| MP4 帧数 | = JSON 帧数（1:1 对齐） | - |
| MP4 fps 标记 | - | 20 fps（硬编码） |

示例（`pick@MASTER_SLAVE_MODE@2026_06_20_15_25_57`）：
- Camera 1149 帧 / 实际时长 38.68s = 29.7 Hz
- MP4 标记 20 fps → MP4 时长 = 1149 / 20 = 57.45s（实际 38.68s 的 1.5 倍）

**影响**：
- JSON 帧与 MP4 帧 1:1 对齐，数据本身没有丢失
- 但 MP4 的 fps 标记是错误的（20fps vs 实际 30Hz），播放时会慢放 1.5 倍
- JSON 内部无时间戳字段，帧间时间间隔由使用者自行定义
- 训练时如果用 MP4 的 fps（20）计算时间，会与实际控制频率（20Hz policy）恰好匹配——这可能是故意的设计，让数据帧率对齐训练时的 policy_hz

**对 Recorder 的指导**：应记录实际时间戳，MP4 编码使用实际采集 FPS（30），不硬编码。数据使用者可根据需要自行重采样。

## 验证结果

使用 `scripts/bench/data_parse.py` 对 5 个 episode 各 50 帧进行了对比验证。

### 完全匹配的字段（MSE ≈ 0，所有 episode）

- `*_position`（follow + master，left + right）
- `*_rotation`（follow + master，left + right）
- `*_joint_pos`（follow + master，left + right）
- `*_gripper`（follow + master，left + right）
- `head_rotation`、`head_pitch`、`head_yaw`
- `lifting_mechanism_position`
- `car_pose_odom_position`、`car_pose_odom_rotation`、`car_pose_odom`
- `velocity_decomposed_odom`

### 有微小偏差的字段（前 50 帧）

- `*_joint_dev`（velocity）：max_err < 0.01，MSE ~1e-5
- `*_joint_cur`（effort）：max_err < 0.03，MSE ~1e-4

### 全 episode 偏差（1149 帧）

对完整 episode 的对比显示，偏差主要集中在快速运动时段，远大于前 50 帧的偏差：

- `*_joint_dev`（velocity）：max_err 可达 **0.85**（`follow_right_joint_dev[6]`）
- `*_joint_cur`（effort）：max_err 可达 **1.85**（`follow_right_joint_cur[0]`）

偏差原因分析：

经与 `data_parse_ros2.py` 提供方确认，`dev`/`cur` 确实是 `velocity`/`effort` 的直接 remap，无额外计算。但验证结果显示同一帧的 `position` 完全匹配而 `velocity`/`effort` 有偏差，这存在矛盾——如果三者来自同一帧消息，不可能 position 对上而 velocity/effort 对不上。

可能的解释：
- `data_parse_ros2.py` 对 velocity/effort 使用了与 position 不同的时间点取值（尽管都来自同一 topic）
- `data_parse_ros2.py` 对 velocity/effort 做了某种平滑处理（JSON 顶层有 `smooth: 1` 标志）
- `data_parse_ros2.py` 内部对 velocity/effort 使用了 header stamp 而非 publish_time 做对齐（但 position 用 publish_time）

具体原因未能确认。偏差在快速运动时段尤为显著。

**对 Recorder 的影响**：如果训练数据需要精确的 velocity/effort，recorder 需要复现 `data_parse_ros2.py` 的时间对齐策略（具体算法未确认）。如果训练只用 position/rotation，则不受影响。

### 未验证的字段

- `car_pose_odom_smooth`：`car_pose_odom` 的平滑版本，具体平滑算法未确认

## SDK Stream 汇总

### JSON 字段对应的 SDK Stream

| SDK Stream | 对应 mcap topic | 频率 | 有时间戳 | 维度 | 备注 |
|-----------|----------------|------|---------|------|------|
| `left_arm.get_end_pose_stream` | `/left_arm/end_pose` | 250 Hz | ✅ | 7 (xyz + quat) | |
| `left_arm.get_joint_states_stream` | `/left_arm/joint_states` | 250 Hz | ❌ | 6 | header stamp 为 None |
| `right_arm.get_end_pose_stream` | `/right_arm/end_pose` | 250 Hz | ✅ | 7 | |
| `right_arm.get_joint_states_stream` | `/right_arm/joint_states` | 250 Hz | ❌ | 6 | |
| `left_gripper.get_joint_states_stream` | `/left_gripper/joint_states` | 250 Hz | ❌ | 1 | |
| `left_gripper.get_position_stream` | - | 250 Hz | ❌ | 1 | |
| `right_gripper.get_joint_states_stream` | `/right_gripper/joint_states` | 250 Hz | ❌ | 1 | |
| `right_gripper.get_position_stream` | - | 250 Hz | ❌ | 1 | |
| `head.get_joint_states_stream` | `/head/joint_states` | 50 Hz | ❌ | 2 (pitch, yaw) | |
| `lift.get_joint_states_stream` | `/lift/joint_states` | 250 Hz | ❌ | 1 | |
| `head_camera.get_rgb_video_stream` | `/camera_head_front/color/image_raw/compressed` | 30 Hz | ✅ | 1280×720 | JPEG bytes |
| `left_arm_camera.get_video_stream` | `/camera1/usb_cam1/image_raw/image_compressed` | 30 Hz | ✅ | 640×480 | JPEG bytes |
| `right_arm_camera.get_video_stream` | `/camera3/usb_cam3/image_raw/image_compressed` | 30 Hz | ✅ | 640×480 | JPEG bytes |
| `chassis.get_odometry_stream` | `/odom` | 50 Hz | ✅ | pose + twist | |
| `master_left_arm.get_end_pose_stream` | `/master_left_arm/end_pose` | ? | ? | 7 | 主臂 |
| `master_left_arm.get_joint_states_stream` | `/master_left_arm/joint_states` | ? | ? | 6 | |
| `master_left_arm.get_gripper_joint_states_stream` | `/master_left_gripper/joint_states` | ? | ? | 1 | gripper 通过 master_arm 组件获取 |
| `master_right_arm.get_end_pose_stream` | `/master_right_arm/end_pose` | ? | ? | 7 | |
| `master_right_arm.get_joint_states_stream` | `/master_right_arm/joint_states` | ? | ? | 6 | |
| `master_right_arm.get_gripper_joint_states_stream` | `/master_right_gripper/joint_states` | ? | ? | 1 | |

注意：
- `joint_states` 的 header stamp 在 SDK 层面为 None（无时间戳），但 mcap 录制时有 publish_time 可用
- `master_*` 组件的频率和时间戳未探测（当前从臂未连接，stream 无数据）
- `master_left_gripper` / `master_right_gripper` 不是独立 SDK 组件，gripper 数据通过 `master_*_arm.get_gripper_joint_states_stream()` 获取

### mcap 中有但 SDK 无对应的 topic

| mcap topic | 消息数 | 说明 |
|-----------|--------|------|
| `/camera_chest_front/color/image_raw/compressed` | 2829 | 胸前相机，SDK 无对应 stream |
| `/camera_head_front/depth/image_raw/compressedDepth` | 797 | 深度图，SDK 有 `head_camera.get_depth_video_stream`（未探测） |
| `/chassis/cmd_vel` | 6792 | 底盘速度指令，SDK 无对应 |
| `/whole_body/*/end_pose` | ~23490 | 全身末端位姿，SDK 无对应（但有 `/left_arm/end_pose` 等） |
| `*_controller/commands` | ~8800 | 控制器指令，SDK 无对应 |
| `/left_arm/wrench_ext_*` | ~23490 | 外力，SDK 有 `get_wrench_ext_*_stream`（未探测） |
| `/right_arm/wrench_ext_*` | ~23490 | 同上 |
| `/audio_server/audiodata_stamped` | 1468 | 音频数据 |
| 其余 | 1-1 | calibration_data, instruction_data 等单次消息 |

## 对 Recorder 实现的指导

### 实现前必须确认的问题

1. **SDK == mcap 一致性**：本文档的所有字段映射基于 mcap 数据，SDK stream 与 mcap 数据的一致性是**未验证的假设**。实现 recorder 前应先做 SDK 实时数据与 mcap 的逐帧对比，确认两者的值、单位、坐标系完全一致。
2. **velocity/effort 时间对齐**：`data_parse_ros2.py` 对 `dev`/`cur` 使用了与 `pos` 不同的时间对齐策略（全 episode 偏差可达 1.85）。如果训练数据需要精确的 velocity/effort，需确认 `data_parse_ros2.py` 的具体对齐算法。如果训练只用 position/rotation，则不受影响。
3. **`car_pose_odom_smooth`**：平滑算法未确认。需确认训练 pipeline 是否读取此字段，如果需要则需逆向其平滑算法。
4. **字段命名**：需确认训练 pipeline 期望的字段名。如果训练代码读取 `pos`/`dev`/`cur`，recorder 应保持兼容；否则建议使用 SDK 原生命名（`position`/`velocity`/`effort`）。

### 实现指导

1. **时间对齐**：recorder 在 robot server 内部直接从 buffer 取同一时刻的数据，不存在跨 topic 对齐问题，比 `data_parse_ros2.py` 的后处理对齐更精确
2. **四元数转欧拉角**：使用 intrinsic `xyz` 顺序，与 `data_parse_ros2.py` 一致
3. **arm + gripper 拼接**：joint 数据需要将 arm(6) + gripper(1) 拼接为 7 维
4. **图像录制**：SDK stream 返回的就是 JPEG bytes，可直接写入视频编码器，无需解码再编码
5. **原生分辨率**：录制时保留原始分辨率（1280×720, 640×480），不做 resize
6. **MP4 帧率**：使用实际采集 FPS（30），不硬编码。`data_parse_ros2.py` 硬编码为 20fps 导致慢放，recorder 应记录真实帧率。需与训练团队确认是否需要 20fps 对齐 policy_hz
7. **`car_pose_odom`**：可从 `/odom` 推导（相对第一帧的 `[Δpos.x, Δpos.y, Δyaw]`），recorder 可直接计算
