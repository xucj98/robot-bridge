# robot-bridge worktree 环境入口

原源库或其 linked worktree 中的 .local/create_worktree.sh 是本机和 wuwen-1 的完整环境入口：

    bash .local/create_worktree.sh BASE_COMMIT NEW_BRANCH WORKSPACE_ROOT

它固定在 WORKSPACE_ROOT/robot-bridge 创建 worktree，链接本库审计过的共享实体并安装独立 .venv。BASE_COMMIT 同时选择目标源码和该 commit 的受管安装逻辑；早于此本地入口合约的 commit 会在创建前拒绝。包装器从 linked worktree 的 .local 调用时仍解析回稳定原源库，不会把临时 worktree 当作共享源。

代码或文档任务只需要源码时，直接在原源库执行 git worktree add 创建自己的 WORKSPACE_ROOT/robot-bridge，不要调用本地安装入口。

## 共享实体

| worktree 路径 | 源实体约束 |
| --- | --- |
| logs、eval_result | ignored 且没有 tracked 冲突；缺失时只在稳定源目录创建。现有 eval 结果保留原位，不迁移。 |
| .local | 指向稳定源目录的本机入口；入口文件必须是可执行的 create_worktree.sh。 |

脚本逐项检查目录类型、git ls-files、git check-ignore 和已有 source 软链接；目标已有文件、目录或软链接时拒绝。bridge 不创建 checkpoint、dataset 或 openpi 根目录，继续由各自仓库的 config 或环境参数引用。

## 安装后检查与实验

入口只创建环境，不启动服务、机器人、GPU 任务或实验。安装成功后，从新 worktree 根目录运行：

    .venv/bin/python scripts/worktree_env_smoke.py

该检查验证 editable 导入、transport codec 和基础依赖。服务、训练和评测另按项目文档启动；正式实验继续固定 commit 并保留既有的命令和输入引用。

scripts/worktree_env/create_worktree_env.sh 保留直接调用能力，供需要其高级选项的维护场景使用；从 linked worktree 直接调用时，显式传入稳定原源库的 --source-root。
