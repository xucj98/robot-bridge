# robot-bridge agent 入口

先读 `docs/design/conventions.md`、`docs/tutorials/development.md` 和
[`docs/worktree_env/README.zh-CN.md`](docs/worktree_env/README.zh-CN.md)。每个任务只在
`Projects/workspace/<task-role-id>/robot-bridge` 建立独立 worktree 和 `.venv`；不要复用或
改动主 checkout、其他 worktree 的 `.venv`、共享 `.venv` 或源码编译产物。

命令从项目根目录执行，路径使用项目根相对路径。机器私有入口写在被忽略的
`.local/README.zh-CN.md`。`logs/`、`eval_result/` 等 ignored 实体保留在共享源 checkout，
新 worktree 只建立软链接。环境通过 `scripts/worktree_env/create_worktree_env.sh` 创建：
`uv.lock` 必须随 commit 固定，安装使用 `uv sync --frozen --link-mode hardlink`，editable
必须指向当前 worktree。正式服务、训练或评测前记录 commit、命令、解释器、锁文件和输入
hash、模型引用；未分配 GPU 时不得启动 GPU 进程。
