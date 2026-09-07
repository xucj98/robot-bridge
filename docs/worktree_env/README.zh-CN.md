# robot-bridge worktree 一键环境

`scripts/worktree_env/create_worktree_env.sh` 在指定 agent workspace 下创建
`robot-bridge` worktree、独立 `.venv` 和 editable 安装；不启动服务、机器人或 GPU。

## 机器私有入口

在共享实体来源 checkout 中创建被忽略的 `.local/README.zh-CN.md`，记录本机 `uv`、共享
standalone CPython 3.11 和 uv cache 的绝对路径。它不进 Git，新 worktree 的 `.local` 仅软链
到该目录。不要把任何已有 `.venv` 写进此文件。

## 创建

从含脚本的 source worktree 根目录执行。`--workspace` 是 agent 独享目录，`--ref` 固定源码
commit；普通任务创建 `codex/...` 分支，review 可用 `--detached`。

```bash
bash scripts/worktree_env/create_worktree_env.sh \
  --workspace "/path/to/Projects/workspace/<task-role-id>" \
  --ref <source-commit> \
  --branch codex/<task-role-id> \
  --source-root "$PWD" \
  --uv <shared-uv> \
  --python <shared-cpython-3.11> \
  --cache-dir <shared-uv-cache>
```

省略 `--source-root` 时，脚本通过 Git common dir 使用主 checkout 作为 `.local`、`logs/` 和
`eval_result/` 的共享实体来源。实施 agent 不应改动主 checkout 时，传入自己的 source
worktree，如上例。目标已存在、分支已存在或输入 ref 不含受版本控制的 `uv.lock` 时，脚本会
停止且不覆盖已有内容。

脚本先检查目标 ref 的 `uv.lock` 与 `pyproject.toml`，再在新 worktree 用：

```bash
uv sync --frozen --link-mode hardlink --extra dev
```

因此每个 worktree 使用同一份随 commit 固定的 lockfile，而不是现场解析依赖。它会验证传入的
解释器是 standalone CPython 3.11、检查 cache 到 `.venv` 的硬链接能力，并打印 source
commit、lockfile SHA-256、解释器和 editable 源码路径。失败时保留 partial worktree 供诊断；
请先用 `git worktree list --porcelain` 核对精确路径后再回收，不要盲目删除目录。

## 共享实体

| worktree 路径 | 实体位置 | 用途 |
| --- | --- | --- |
| `.local` | 共享源 checkout | 本机 uv、解释器和路径说明 |
| `logs/` | 共享源 checkout | 服务与本地验证日志 |
| `eval_result/` | 共享源 checkout | 离线评测和汇总结果 |

`logs/` 与 `eval_result/` 若缺失，脚本只会在共享源已忽略且无 tracked 冲突时创建真实目录；
`.local/README.zh-CN.md` 必须由使用者先写好。bridge 不创建 checkpoint、dataset 或 openpi
根目录，这些继续由各自仓库的 config 或环境参数引用。

## 无 GPU smoke

从新 worktree 根目录运行：

```bash
.venv/bin/python scripts/worktree_env_smoke.py
<uv> --cache-dir <shared-uv-cache> pip check --python .venv/bin/python
```

smoke 检查 `robot_bridge` editable 路径、transport codec 和基础依赖；不连接机器人、不访问
GPU。正式服务、训练或评测前固定 commit 并记录命令、解释器、`uv.lock` hash、模型和输入
引用。
