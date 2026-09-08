# robot-bridge agent 入口

robot-bridge 连接 policy 与机器人或仿真器，并提供遥操作和 takeover 能力。

## 按任务阅读

- 修改代码或 review：[`设计原则与开发规范`](docs/design/conventions.md)。
- 创建 worktree 或安装环境：[`环境说明`](docs/worktree_env/README.zh-CN.md)。
- 真机部署：按需阅读 [`开发指南`](docs/tutorials/development.md) 和目标设备文档。

## 开发约定

server 负责请求分发，controller 负责设备细节，scheduler 负责任务语义和上下文。修改执行与接管流程时，保留已经验证的通信和控制机制，按照开发规范验证改动。

仿真评测的结果格式和保存位置由仿真器侧决定；相关任务同时阅读仿真库的实验规范。

## 工作区与交付

讨论、只读调查和监控无需创建环境。修改代码和独立 review 使用自己的 worktree，已有工作区继续使用；文档修改无需安装环境。

需要完整环境时，从原仓库 `/mnt/public/xcj/Projects/robot-bridge` 调用 `.local/create_worktree.sh <base-commit> <new-branch-name> <workspace-root>`。这个本地入口调用本库受 Git 管理的脚本，由后者建立所需共享软链接，安装当前 worktree 的独立环境。

命令从仓库根目录执行，设备配置和测试按开发规范处理。交付 commit、验证结论和成果位置，按任务安排清理临时文件与 workspace；仍在运行的服务明确交接负责人。

本集群后续工作日志统一写入 `/mnt/public/xcj/Projects/agent-workflow/.worklogs/<task-id>.md`。跨库工作前读取目标库 `AGENTS.md`。
