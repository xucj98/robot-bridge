# ROS2 底层接口文档

> 与代码同步维护的 as-built 文档；最后核对：2026-07-19。

本文档记录通过 ROS2 直接控制主臂和从臂的方法，作为 SDK gRPC 接口的补充。

## 网络拓扑

- **从臂（机器人）**: `x1pro.example.org`，SSH 别名 `x1pro`
- **主臂**: `policy.example.org`，SSH 别名 `x1pro-m`
- 两者都运行 Docker，ROS2 Jazzy，DDS 域 ID 为 0

## 从臂控制

### 控制指令 Topic

SDK 的 `set_end_pose()` / `set_joint_positions()` 最终发布到以下 ROS2 topic：

| SDK 接口 | ROS2 Topic | 类型 |
|----------|-----------|------|
| `right_arm.set_end_pose()` | `/right_arm_cartesian_controller/pose_cmd` | `geometry_msgs/msg/PoseStamped` |
| `left_arm.set_end_pose()` | `/left_arm_cartesian_controller/pose_cmd` | `geometry_msgs/msg/PoseStamped` |

> **注**: `set_joint_positions()` 对应的 topic 未实测，根据从臂配置文件 `/opt/xr/bot/sdk_server/share/sdk_server/config/ex001/right_arm.yml` 中的 `joint_positions_pub: "/right_arm_joint_controller/commands"`（`std_msgs/msg/Float64MultiArray`），待验证。

**`set_end_pose` 单次发布即可**，底层控制器（`dual_arm_cartesian_controller`）会自主完成轨迹插值和平滑运动，不需要持续发送。

### 直接通过 ROS2 控制从臂

```bash
# SSH 进从臂，在 ex001-ex001_app-1 容器内执行
ssh x1pro "docker exec ex001-ex001_app-1 bash -c '
  source /opt/ros/jazzy/setup.bash
  source /opt/xr/bot/setup.bash
  ros2 topic pub --once /right_arm_cartesian_controller/pose_cmd geometry_msgs/msg/PoseStamped \\
    \"{header: {frame_id: ''}, pose: {position: {x: 0.0, y: 0.0, z: 0.1}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}\"
'"
```

### 状态读取 Topic

| 数据 | ROS2 Topic | 类型 |
|------|-----------|------|
| 右臂关节状态 | `/right_arm/joint_states` | `sensor_msgs/msg/JointState` |
| 左臂关节状态 | `/left_arm/joint_states` | `sensor_msgs/msg/JointState` |
| 右臂末端位姿 | `/right_arm/end_pose` | `geometry_msgs/msg/PoseStamped` |
| 左臂末端位姿 | `/left_arm/end_pose` | `geometry_msgs/msg/PoseStamped` |
| 全部关节状态 | `/joint_states` | `sensor_msgs/msg/JointState` |
| TF 变换 | `/tf` | `tf2_msgs/msg/TFMessage` |

### robot-bridge 自己发布的 Topic

| 数据 | ROS2 Topic | 类型 |
|------|-----------|------|
| 动作来源（idle/teleop/autonomous） | `/robot_bridge/action_source` | `std_msgs/msg/String` |

这是**唯一**由 robot-bridge 发布的 topic，目的是把动作来源录进 mcap（见
[data-collection-format.md](data-collection-format.md)）。robot 主机上没有 ROS2
环境，所以发布器是 recorder 容器内的常驻 rclpy 进程，由从臂 robot server 通过
stdin 喂值（`robot_bridge/robot/controllers/x1pro/source_publisher.py`）。

手动查看：

```bash
ssh x1pro "docker exec ex001-recorder-1 bash -c '
  source /opt/ros/jazzy/setup.bash
  ros2 topic echo /robot_bridge/action_source
'"
```

## 主臂控制

### 模式切换

SDK 只支持 `MANIPULATOR_END_POSE`(0) 和 `MANIPULATOR_JOINT_POSITIONS`(1) 两种模式。切换到遥操/重力补偿模式需要通过 ROS2 service。

**Service**: `/realtime_controller_manager/switch_controller_mode`
**类型**: `protocol/srv/SwitchControllerMode`

```python
# 请求
uint8 mode    # EnumControllerMode 枚举值

# 响应
uint8 status
#  0 = 未指定, 1 = 成功, 2 = 失败, 3 = 硬件未使能
```

**常用模式值**：

| mode | 说明 |
|------|------|
| 1 | 空闲 |
| **2** | **遥操/重力补偿（人手可自由推动主臂）** |
| 10 | 主臂回零位 |
| 18 | 主臂关节控制（SDK）——代码未接入（`_MODE_MAP` 只有 1/2/19） |
| **19** | **主臂末端控制（SDK）** |

### 切换到遥操模式

```bash
ssh x1pro-m "docker exec ex001_master-debug-1 bash -c '
  source /opt/ros/jazzy/setup.bash
  source /opt/xr/bot/setup.bash
  ros2 service call /realtime_controller_manager/switch_controller_mode \\
    protocol/srv/SwitchControllerMode \"{mode: 2}\"
'"
```

### 切换到 SDK 末端控制模式

```bash
ssh x1pro-m "docker exec ex001_master-debug-1 bash -c '
  source /opt/ros/jazzy/setup.bash
  source /opt/xr/bot/setup.bash
  ros2 service call /realtime_controller_manager/switch_controller_mode \\
    protocol/srv/SwitchControllerMode \"{mode: 19}\"
'"
```

### 查询当前模式

**Topic**: `/realtime_controller_manager/mode_controller_enabled_status`
**类型**: `protocol/msg/ModeControllerEnabledStatus`

```bash
ssh x1pro-m "docker exec ex001_master-debug-1 bash -c '
  source /opt/ros/jazzy/setup.bash
  source /opt/xr/bot/setup.bash
  ros2 topic echo /realtime_controller_manager/mode_controller_enabled_status --once
'"
```

输出：
```
mode: 2                    # 当前模式（见上表）
ready: true                # 控制器是否就绪
motion_planner_status: 3   # 规划器状态 (1=IDLE, 2=PROCESSING, 3=FINISH, 4=ERROR)
```

### 完整模式枚举（EnumControllerMode）

| mode | 常量名 | 说明 |
|------|--------|------|
| 0 | UNSPECIFIED | 未指定 |
| 1 | IDLE | 空闲 |
| 2 | TELEOPERATION | 主臂重力补偿/遥操 |
| 3 | JOINT_REPLAY | 关节控制回放 |
| 4 | JOINT_INFERENCE | 关节控制推理 |
| 5 | END_CONTROL_REPLAY | 末端控制回放 |
| 6 | END_CONTROL_INFERENCE | 末端控制推理 |
| 7 | INFERENCE_TAKE_OVER | 推理中接管 |
| 8 | MASTER_ARM_ALIGN | 接管前主臂对齐从臂 |
| 9 | ROBOT_HOMING | 机器人关节回零位 |
| 10 | MAIN_ARM_HOMING | 主臂关节回零位 |
| 11 | ALL_HOMING | 所有设备回零位 |
| 12 | WBC_TELEOP | 全身运控遥操 |
| 13 | ENDPOSE_TELEOP | 主从末端摇操 |
| 14 | JOINT_TELEOP | 主从关节摇操 |
| 15 | VR_ARM_TELEOP | VR 双臂摇操 |
| 16 | GRIPPER_RELEASE | 夹爪释放 |
| 17 | VR_TAKEOVER | VR 接管 |
| 18 | MASTER_ARM_JOINT | 主臂关节控制（SDK） |
| 19 | MASTER_ARM_POSE | 主臂末端控制（SDK） |
| 20 | JOINT_INFERENCE_FOLLOW | 关节推理模式主臂跟随 |
| 21 | POSE_INFERENCE_FOLLOW | 末端推理模式主臂跟随 |
| 22 | SLACKING_OFF | 双臂下垂 |
| 23 | BAGGING | 打包模式 |

## 注意事项

1. **SDK 会过滤重复指令**：如果目标位姿和当前位姿相同，SDK 不会向 ROS2 发布消息。
2. **从臂平滑插值在底层控制器完成**：SDK 只发一次目标位姿，`dual_arm_cartesian_controller` 自主完成轨迹规划和插值。绕过 SDK 直接通过 ROS2 发布效果相同，不会更快。
3. **主臂需要持续发送指令**：主臂的控制器设计不同，`set_end_pose()` 需要在循环中持续发送（如 50Hz），单次指令几乎不运动。
4. **SSH + docker exec 执行 ROS2 命令**：所有命令需要先 source ROS2 环境和 bot 环境。
5. **PC 直连 ROS2**：如果 PC 安装了 ROS2 Jazzy 且与主臂/从臂在同一子网，可通过 DDS 直接通信，不需要 SSH。
