# robot-bridge agent 入口

robot-bridge 连接 policy 与机器人或仿真器，保留真机执行、遥操作和 takeover 的既有机制。

## 开工前阅读

- 修改代码或进行代码 review：阅读 [`docs/design/conventions.md`](docs/design/conventions.md)，以其中的职责、通信、参数和测试约定为本库开发原则。
- 修改环境或创建 worktree：阅读 [`docs/worktree_env/README.zh-CN.md`](docs/worktree_env/README.zh-CN.md)。
- 真机部署任务按需阅读 [`docs/tutorials/development.md`](docs/tutorials/development.md) 和目标设备文档；其中的部署操作适用于目标设备，当前开发集群入口由本地脚本提供。
- 跨库任务按分配读取公共协作规则；操作仿真库或 policy 库前读取目标库 `AGENTS.md` 与相关规范。同一任务已读且未变化的规范无需重复读取。

## 开发边界

server 负责分发，controller 负责设备细节，scheduler 负责任务语义和上下文。执行循环保留 wait-condition `get_obs`、action chunk 的 WebSocket 通信与遥操作 UDP；修改接管和控制链路时按开发原则验证。

模型 backend 保留现有算法行为并提供 reset；当前按一个 scheduler 对接一个 robot 和一个 policy 工作。仿真评测的产物格式和目录由仿真器侧负责，RMBench 结果写入它自己的 `eval_result/<exp-group>/<run>`。

## 工作区、验证与交付

讨论、只读调查和监控无需创建 worktree 或环境。实施和独立 review 使用各自 worktree；文档任务只需代码。已在分配的 worktree 时继续使用，需要执行代码时才准备独立 `.venv`。

原仓库 `.local/create_worktree.sh <base-commit> <new-branch-name> <workspace-root>` 提供本集群入口。共享路径由本库脚本维护，editable 指向当前 worktree；按锁文件安装，包缓存中的 hardlink 文件保持独立修改边界。

命令从仓库根目录运行，机器与设备参数沿用本库约定。验证按 `conventions.md` 的测试与启动脚本边界执行；正式评测同时遵循仿真器实验规范，GPU 按任务分配使用。

交付代码 commit、验证结论和正式成果位置，清理已验收 smoke 与临时文件；Manager 接收后回收 workspace。运行中的服务或实验明确负责人、结果位置和所依赖的环境。
