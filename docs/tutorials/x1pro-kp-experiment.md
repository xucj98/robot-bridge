# X1 Pro 从臂 Kp（joint_stiffness）实验

本文记录在 X1 Pro 从臂上临时修改机械臂控制刚度、验证效果、恢复原值，以及将实验结果永久化的流程。

本文基于 `lm-x1pro`（`xr-ex001-85`）的实测环境：

- 厂商底层运行在 Docker Compose/Portainer 项目 `ex001` 中；
- 核心控制容器为 `ex001-ex001_app-1`；
- `robot-bridge` 从臂服务运行在宿主机 tmux 会话 `rb_robot` 中；
- 实际加载的从臂型号配置为 `ex001_6dof_hy_1.0.yaml`；
- `robot-bridge` 末端位姿控制使用 `dual_arm_cartesian_controller`。

> **安全警告**：刚度参数直接影响机械臂响应、振动和冲击。实验前确保机器人周围无人、机械臂有足够活动空间且急停可用。修改和重启底层控制器期间不要操作机器人。第一次只做小幅修改，并从空载、小位移、单步模式开始验证。

## 1. Kp 在当前控制器中的名称

在当前从臂配置中，通常被口头称为 `kp` 的机械臂位置刚度参数是：

```yaml
joint_stiffness
```

与之对应的阻尼参数是：

```yaml
joint_damping
```

当前实际加载的配置文件位于容器内：

```text
/opt/xr/bot/ex001_app/share/ex001_app/ros_control_config/slaves/ex001_6dof_hy_1.0.yaml
```

端到端末端位姿控制对应的配置段是：

```yaml
dual_arm_cartesian_controller:
  ros__parameters:
    joint_damping: [20.0, 20.0, 20.0, 0.8, 0.8, 1.0,
                    20.0, 20.0, 20.0, 0.8, 0.8, 1.0]
    joint_stiffness: [400.0, 400.0, 400.0, 66.0, 33.0, 30.0,
                      400.0, 400.0, 400.0, 66.0, 33.0, 30.0]
```

数组含义：

```text
[左臂 J1, J2, J3, J4, J5, J6, 右臂 J1, J2, J3, J4, J5, J6]
```

配置文件中还有 `wbc_controller`、`full_wbc_controller`、左右关节控制器和回零控制器的同名参数。它们用于不同控制模式，不能对整个文件进行无差别替换。

## 2. 为什么不把 `ros2 param set` 当作可靠调参方法

可以查看当前 ROS2 参数：

```bash
docker exec ex001-ex001_app-1 bash -lc '
source /opt/ros/jazzy/setup.bash
source /opt/xr/bot/setup.bash
ros2 param get /dual_arm_cartesian_controller joint_stiffness
'
```

也可以执行类似的参数写入命令：

```bash
ros2 param set /dual_arm_cartesian_controller joint_stiffness '[...]'
```

但是，`Set parameter successful` 只证明 ROS2 节点接受并保存了参数值，不证明实时控制器内部的刚度矩阵已经更新。

当前安装的机械臂控制器定义了内部 `joint_stiffness_` 成员，但没有发现对应的动态参数回调。参数只在控制器配置阶段读入。对于一次性实验，优先使用 robot-bridge
控制界面的“Kp/Kd 实验调节”：它在 idle 下导出完整参数、卸载并用新参数重载
`dual_arm_cartesian_controller`，随后读回验证，失败自动回滚。该过程约中断 2～5 秒，
不会修改正式 YAML，容器重启后恢复 YAML 值。

需要永久修改或控制界面不可用时，才采用本文后续的 YAML 方式：

1. 停止上层动作来源；
2. 修改实际加载的 YAML；
3. 重启底层控制容器，使控制器重新加载 YAML；
4. 重新读取参数并进行小范围验证。

## 3. 实验前记录基线

先记录实验时间、任务、负载、原始参数和准备使用的测试参数。建议每次只改变一组参数。

登录从臂：

```bash
ssh lm-x1pro
```

确认当前进程实际加载的型号配置：

```bash
docker exec ex001-ex001_app-1 bash -lc \
  "ps -ef | grep x2robot_control_node | grep -v grep"
```

输出中应包含：

```text
--params-file .../slaves/ex001_6dof_hy_1.0.yaml
```

如果新机器加载的是其他型号文件，必须以进程命令行中的文件为准，不能照搬本文路径。

记录当前参数：

```bash
docker exec ex001-ex001_app-1 bash -lc '
source /opt/ros/jazzy/setup.bash
source /opt/xr/bot/setup.bash
ros2 param get /dual_arm_cartesian_controller joint_stiffness
ros2 param get /dual_arm_cartesian_controller joint_damping
'
```

## 4. 停止上层控制

在 Mac 上停止 scheduler 和从臂 `robot-bridge` 服务，避免重启底层期间收到动作：

```bash
ssh lm-x1pro-m 'tmux kill-session -t rb_scheduler 2>/dev/null || true'
ssh lm-x1pro 'tmux kill-session -t rb_robot 2>/dev/null || true'
```

只关闭 Mac 上的 `takeover_e2e` 会话不够，因为远端 `rb_scheduler` 和 `rb_robot` tmux 会话可以继续运行。

进入从臂并检查控制器状态：

```bash
ssh lm-x1pro

docker exec ex001-ex001_app-1 bash -lc '
source /opt/ros/jazzy/setup.bash
source /opt/xr/bot/setup.bash
ros2 control list_controllers
'
```

修改前建议确认：

- `dual_arm_cartesian_controller` 为 `inactive`；
- `left_arm_joint_controller` 和 `right_arm_joint_controller` 为 `inactive`；
- 没有 autonomous、teleop 或 homing 动作正在执行；
- `safety_controller` 和状态 broadcaster 保持正常。

## 5. 备份并创建实验配置

以下命令均在从臂 `lm-x1pro` 上执行。

定义容器内配置路径：

```bash
CFG=/opt/xr/bot/ex001_app/share/ex001_app/ros_control_config/slaves/ex001_6dof_hy_1.0.yaml
```

创建宿主机实验目录，并从容器复制原始配置：

```bash
mkdir -p ~/kp_experiment

docker cp \
  ex001-ex001_app-1:$CFG \
  ~/kp_experiment/original.yaml
```

保留原件，创建实验版本：

```bash
cp ~/kp_experiment/original.yaml ~/kp_experiment/test.yaml
```

可选：记录校验和，便于确认恢复文件没有变化：

```bash
sha256sum ~/kp_experiment/original.yaml
```

## 6. 修改实验参数

编辑实验文件：

```bash
nano ~/kp_experiment/test.yaml
```

只修改下面这个配置段中的 `joint_stiffness`：

```yaml
dual_arm_cartesian_controller:
  ros__parameters:
    joint_stiffness: [...12 个数...]
```

建议第一次只改变 5%～10%，并保持左右臂对称。例如，将当前值降低 5% 的计算示例为：

```yaml
joint_stiffness: [380.0, 380.0, 380.0, 62.7, 31.35, 28.5,
                  380.0, 380.0, 380.0, 62.7, 31.35, 28.5]
```

这只是计算示例，不是厂商推荐值。正式实验前需要确认控制器参数的单位、允许范围和负载条件。

调参影响：

- 增大刚度：响应更硬、静态跟踪误差可能减小，但振动、冲击和不稳定风险上升；
- 减小刚度：机械臂更软，但跟踪误差可能增大、响应变慢；
- 只改变刚度而不改变阻尼会同时改变系统阻尼比。

不要在第一次实验中翻倍，也不要直接降到接近零。

## 7. 将实验 YAML 写回容器

将实验文件复制回实际加载路径：

```bash
docker cp \
  ~/kp_experiment/test.yaml \
  ex001-ex001_app-1:$CFG
```

写回后检查目标配置段：

```bash
docker exec ex001-ex001_app-1 bash -lc \
  "grep -n -A35 '^dual_arm_cartesian_controller:' '$CFG' | grep -E 'dual_arm|joint_damping|joint_stiffness'"
```

如果输出不是预期值，不要重启控制器，先修正文件。

## 8. 重启底层控制器并验证加载

再次确认现场安全，然后重启核心控制容器：

```bash
docker restart ex001-ex001_app-1
```

该操作会暂时中断硬件接口和实时控制。等待约 30 秒后检查：

```bash
docker ps --filter name=ex001-ex001_app-1
ss -ltnp | grep ':50051'
```

重新读取控制器参数：

```bash
docker exec ex001-ex001_app-1 bash -lc '
source /opt/ros/jazzy/setup.bash
source /opt/xr/bot/setup.bash
ros2 param get /dual_arm_cartesian_controller joint_stiffness
'
```

输出必须与 `test.yaml` 中的实验值一致。然后检查控制器和底层日志：

```bash
docker exec ex001-ex001_app-1 bash -lc '
source /opt/ros/jazzy/setup.bash
source /opt/xr/bot/setup.bash
ros2 control list_controllers
'

docker logs --tail 200 ex001-ex001_app-1
```

出现控制器加载失败、参数维度错误、硬件异常或持续实时循环告警时，不要继续启动上层服务。

## 9. 重新启动上层并进行小范围实验

回到 Mac：

```bash
cd ~/Projects/robot-bridge
source ~/.robot_bridge_env.sh
bash scripts/launch/x1pro_takeover.sh
```

进入 tmux：

```bash
tmux attach -t takeover_e2e
```

开始时保持 scheduler 为：

```text
idle + 暂停/单步
```

建议按以下顺序验证：

1. 空载观察，无异常声音和自激振动；
2. 使用很小的目标位移；
3. 单步执行；
4. 比较跟踪误差、超调、稳定时间和振动；
5. 检查 `ex001-ex001_app-1`、`rb_robot` 和 scheduler 日志；
6. 结果稳定后再逐步扩大测试范围。

每轮实验只改变一项，记录参数、负载、目标轨迹、误差和异常现象。不要用主观手感代替日志和测量数据。

## 10. 恢复原始参数

先按第 4 节停止 scheduler 和 `rb_robot`，确认机械臂处于安全状态。然后在从臂执行：

```bash
CFG=/opt/xr/bot/ex001_app/share/ex001_app/ros_control_config/slaves/ex001_6dof_hy_1.0.yaml

docker cp \
  ~/kp_experiment/original.yaml \
  ex001-ex001_app-1:$CFG

docker restart ex001-ex001_app-1
```

等待底层恢复后确认原始值：

```bash
docker exec ex001-ex001_app-1 bash -lc '
source /opt/ros/jazzy/setup.bash
source /opt/xr/bot/setup.bash
ros2 param get /dual_arm_cartesian_controller joint_stiffness
'
```

原始值应为：

```text
[400.0, 400.0, 400.0, 66.0, 33.0, 30.0,
 400.0, 400.0, 400.0, 66.0, 33.0, 30.0]
```

## 11. 修改的持久性

直接写入容器文件系统的实验配置具有以下特性：

| 操作 | 修改是否保留 |
|------|--------------|
| `docker restart ex001-ex001_app-1` | 通常保留 |
| 整机重启 | 通常保留 |
| Portainer 更新/重新部署 Stack | 可能丢失 |
| Compose 强制重建容器 | 丢失 |
| 厂商软件升级 | 丢失或被新版本覆盖 |

因此直接修改容器适合短期实验，不适合作为最终部署方案。

## 12. 将验证后的配置永久化

实验完成并确认参数有效后，可以把配置保存到从臂宿主机：

```text
/home/xr/robot-config/ex001_6dof_hy_1.0.yaml
```

然后在 Portainer 的 `ex001` Stack 中，为 `ex001_app` 服务增加只读 bind mount：

```yaml
services:
  ex001_app:
    volumes:
      - /home/xr/robot-config/ex001_6dof_hy_1.0.yaml:/opt/xr/bot/ex001_app/share/ex001_app/ros_control_config/slaves/ex001_6dof_hy_1.0.yaml:ro
```

更新 Stack 会重建容器。执行前应：

1. 导出并备份当前 Portainer Stack 配置；
2. 停止 scheduler 和 `rb_robot`；
3. 确认 bind mount 的宿主机文件存在且 YAML 合法；
4. 确认机器人处于安全状态；
5. 更新后重新检查 `50051`、控制器参数和底层日志。

也可以修改厂商控制器软件包并重新构建自定义镜像。这种方式版本管理更完整，但维护和升级成本更高。

## 13. 快速检查清单

实验前：

- [ ] 机器人周围无人，急停可用；
- [ ] 已停止 `rb_scheduler` 和 `rb_robot`；
- [ ] 目标运动控制器为 `inactive`；
- [ ] 已确认实际加载的型号 YAML；
- [ ] 已备份原始 YAML 和校验和；
- [ ] 每次只做小幅、单变量修改。

实验后：

- [ ] `ex001-ex001_app-1` 正常运行；
- [ ] `50051` 正常监听；
- [ ] ROS2 读取到的参数与实验值一致；
- [ ] 从 `idle`、空载、小位移、单步开始；
- [ ] 已记录实验数据和日志；
- [ ] 知道如何恢复 `original.yaml`。
