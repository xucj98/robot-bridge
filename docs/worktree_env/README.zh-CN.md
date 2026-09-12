# robot-bridge worktree 环境入口

在 robot-bridge 原源库或已有 worktree 的根目录运行：

    bash .local/create_worktree.sh BASE_COMMIT NEW_BRANCH WORKSPACE_ROOT

- `BASE_COMMIT`：要使用的源码提交。
- `NEW_BRANCH`：新 worktree 的 Git 分支名。
- `WORKSPACE_ROOT`：工作空间目录。创建完成后，仓库位于 `WORKSPACE_ROOT/robot-bridge`，环境位于 `WORKSPACE_ROOT/robot-bridge/.venv`。

进入新 worktree 后，使用它自己的 Python 运行命令和 CPU 检查：

    cd WORKSPACE_ROOT/robot-bridge
    .venv/bin/python scripts/worktree_env_smoke.py

服务、机器人部署、训练和评测请按[开发指南](../tutorials/development.md)和相应项目文档运行。
