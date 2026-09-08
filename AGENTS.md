# robot-bridge agent 入口

robot-bridge 连接 policy 与机器人或仿真器，并提供遥操作和 takeover 能力。

## 按任务阅读

- 修改代码或 review：[`设计原则与开发规范`](docs/design/conventions.md)。
- 创建 worktree 或安装环境：[`环境说明`](docs/worktree_env/README.zh-CN.md)。
- 真机部署：按需阅读 [`开发指南`](docs/tutorials/development.md) 和目标设备文档。

## 开发约定

server 负责请求分发，controller 负责设备细节，scheduler 负责任务语义和上下文。修改执行与接管流程时，保留已经验证的通信和控制机制，按照开发规范验证改动。

仿真评测的结果格式和保存位置由仿真器侧决定；相关任务同时阅读仿真库的实验规范。

命令从仓库根目录执行，设备配置和测试按开发规范处理。
