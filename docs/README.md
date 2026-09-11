# 文档索引

按四类组织：**tutorials**（手把手跑通）、**reference**（接口契约，查表用）、
**design**（架构与设计论证）、**bench**（实验报告，一次性快照）。

维护约定：reference 与标注 as-built 的 design 文档随代码更新；bench 与历史
设计提案头部盖日期/commit 戳，不再逐条同步，以代码为准；**未实现提案**头部标注
撰写日期，落地后改 as-built、放弃则降级为历史提案。

## tutorials/ — 教程

| 文档 | 内容 |
|------|------|
| [quick-start.md](tutorials/quick-start.md) | 从零跑通三端部署（policy/从臂/主臂 + 端到端测试） |
| [development.md](tutorials/development.md) | 开发指南：本地开发模式、代码同步与部署、RB_* 环境变量表、远端 tmux、测试 |
| [policy-server.md](tutorials/policy-server.md) | Policy server 部署（openpi 环境 + robot-bridge 安装、离线验证） |
| [policy-manager.md](tutorials/policy-manager.md) | Policy manager 部署与使用（训练服务器增删、模型同步、多实例部署、开机自启、故障排查） |
| [x1pro.md](tutorials/x1pro.md) | X1Pro 机器人侧部署细节（自动部署脚本、代理、手动步骤） |
| [wash-cup-memory.md](tutorials/wash-cup-memory.md) | wash-cup Memory v1 full/serial 的 Policy Manager 与 x1pro takeover 现场部署检查 |
| [x1.md](tutorials/x1.md) | X1 (turtle2) 机器人侧部署（nics-x1 单机实录，暂无一键部署脚本）：容器内 ROS1 直控、Python 3.8 约束、diversity 挂载布局、WiFi 延迟注意 |

## reference/ — 接口参考

| 文档 | 内容 |
|------|------|
| [robot-server-api.md](reference/robot-server-api.md) | robot server 全部命令与字段；X1 Pro / X1 / Master / Offline controller 差异 |
| [policy-server-api.md](reference/policy-server-api.md) | policy server 命令、checkpoint metadata 字段；Mock / Move / OpenPI backend |
| [scheduler-control-ui.md](reference/scheduler-control-ui.md) | 操作 Web UI 与 control 协议、动作表、快捷键、远端 tmux 会话 |
| [memory-v1-scheduler.md](reference/memory-v1-scheduler.md) | Memory v1 scheduler 反馈契约，以及旧 full H50/K30 的显式 F0 行选择诊断 |
| [policy-manager-api.md](reference/policy-manager-api.md) | Policy manager 的 WS 命令面、status 结构、端口冲突错误、本地目录与 sidecar、训练服务器列表的权威规则 |
| [data-collection-format.md](reference/data-collection-format.md) | 数据采集与训练格式：robot-bridge 实际产出（权威）+ 厂商格式对照 |
| [ros2-interface.md](reference/ros2-interface.md) | 底层 ROS2 话题/服务/模式值（主臂模式切换、录制容器） |

## design/ — 设计文档

| 文档 | 性质 | 内容 |
|------|------|------|
| [architecture.md](design/architecture.md) | as-built | 三服务架构、scheduler 主循环与子类接口、传输层、端口约定 |
| [conventions.md](design/conventions.md) | as-built | 设计原则与规范：参数四层、职责划分、transport/端口/命名、抽象时机 |
| [x1pro-server.md](design/x1pro-server.md) | as-built | X1 Pro controller 三进程架构、时间戳缓冲、UDP 遥操路径 |
| [takeover-state-machine.md](design/takeover-state-machine.md) | as-built | takeover scheduler 的状态清单与事件耦合分析 |
| [master-takeover.md](design/master-takeover.md) | 历史提案 | 主臂接管的设计论证（通信选型、统一 buffer、时钟/延迟估计推导）；落地细节以代码为准 |
| [policy-manager-ux.md](design/policy-manager-ux.md) | as-built | Policy Manager 交互设计：模型同步/部署 Web 页面的信息架构与核心流程（多实例选 GPU/端口、训练服务器增删）|
| [policy-manager.md](design/policy-manager.md) | as-built | Policy Manager 实现设计：目录布局、后端描述符、训练服务器列表、同步队列、多实例生命周期与显存换算、控制面协议 |
| [launcher.md](design/launcher.md) | as-built | 主臂机上的常驻启动器：ssh 授权、现场设置热改（写 `~/.robot_bridge_env.sh`）、经 tmux 会话启停主臂/从臂/scheduler |
| [unified-sim-real-runtime.md](design/unified-sim-real-runtime.md) | 设计提案 | 统一 canonical openpi、RMBench 仿真 controller、sim/real rollout 与组合式 scheduler 的目标架构、迁移计划和验收标准 |
| [shared-memory-schema-and-scheduler.zh-CN.md](design/shared-memory-schema-and-scheduler.zh-CN.md) | 设计提案（2026-09-09） | 统一 memory 语义、模型表示、反馈时序与多字段 replay/UI；含 wash-cup 数据规则 |

## bench/ — 实验与优化报告

| 文档 | 快照时间 | 内容 |
|------|---------|------|
| [image-transport-optimization.md](bench/image-transport-optimization.md) | 2026-06 | 图像 resize+JPEG 传输优化（设计沿用至今） |
| [robot-server-optimization.md](bench/robot-server-optimization.md) | 2026-06 | 单进程时代的 CPU/线程优化（架构已被多进程重构取代） |
| [x2robot-x1pro-sdk-stream.md](bench/x2robot-x1pro-sdk-stream.md) | 2026-06 | SDK 流式接口特性测量与选型（流并发/缓冲结论仍有效） |
| [drawer-pi05-offline-replay-20260908.zh-CN.md](bench/drawer-pi05-offline-replay-20260908.zh-CN.md) | 2026-09-08 | 两个 Pi0.5 drawer 模型的 5 episode offline replay 验收 |
