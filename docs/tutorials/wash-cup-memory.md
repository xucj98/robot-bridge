# wash-cup full 现场 TUI 调试手册

本手册使用 `scripts/launch/x1pro_takeover.sh` 调试已由 Policy Manager 部署的 wash full
policy。Memory v1 schema 随 `robot-bridge` 源码位于 `robot_bridge.memory_config`；现场不需要
OpenPI checkout、`openpi-client` wheel 或手工 Python 包安装。

full 通过后再单独切换 serial。启动服务、连上 :8088 或读到 metadata 都不代表真机动作验收。

## 固定交付流程

在现场 WSL 的已审核 bridge checkout 中执行。先加载机器私有配置；其中的 SSH target、URL 和
解释器路径只保留在 `~/.robot_bridge_env.sh`，不写进 Git：

```bash
source ~/.robot_bridge_env.sh
required_rb_vars=(
  RB_POLICY_SSH RB_ROBOT_SSH RB_MASTER_SSH RB_SCHEDULER_SSH
  RB_POLICY_URL RB_ROBOT_URL RB_MASTER_URL
)
for var in "${required_rb_vars[@]}"; do
  [[ -n "${!var:-}" ]] || { echo "missing $var"; exit 2; }
done
# source/手填变量都要 export；新 tmux server 才会继承它们。
export "${required_rb_vars[@]}"
# 旧 tmux server 不会自动刷新环境，先显式覆盖全局值。
if tmux list-sessions >/dev/null 2>&1; then
  for var in "${required_rb_vars[@]}"; do
    tmux set-environment -g "$var" "${!var}"
  done
fi

bash scripts/utils/push_code.sh auto
bash scripts/launch/x1pro_takeover.sh
```

`push_code.sh auto` 将当前 bridge checkout 同步到已配置的去重目标；其中包含
`robot_bridge.memory_config`，不会传模型、安装完整 OpenPI、改 Policy Manager 或重启服务。
若 scheduler 已有同组服务，先走现场既有的正常交接/停止流程；同步代码本身不会终止它们，也不能
把旧进程当作已加载新代码。

GUI 后台可以常驻。GUI 和 TUI 都能启动主臂、从臂和 scheduler，因此同一时刻只让一个入口拥有
这组三项服务；不要在 TUI 启动后再用 GUI 启动同组服务。

默认 TUI 路径保持既有 policy pane 的端口占用 skip。`RB_POLICY_PORT` 是 policy 主机的本地
监听基准，`RB_POLICY_URL` 是 scheduler 连接 full child 的地址；两者不必相同。不要仅因使用
Policy Manager 强制增加 `--skip-policy`。

## 启动后检查

TUI 创建四个 pane 后，在 scheduler 的控制 UI `:8088` 核对：

- full metadata 为 native S2M、14D、15 Hz、H50、K30，且有 Memory v1 `phase`；
- scheduler 初始状态为 `idle`，`memory_diagnostics` 显示 `planned_k: 30`；
- 一个完整 full chunk 的 completion 后才出现 `actual_k: 30`、`model_index: 29`、`row_number: 30`。

只有现场操作员按安全流程明确放行后，才从 idle 切换到 teleop 或 autonomous。homing、execute、UDP
动作和真机验收均由现场流程单独执行。

## serial 切换

full 验收通过后，在 Policy Manager 建立 serial 的独立实例，把 shell 的 `RB_POLICY_URL` 改为该
实例地址，再重复同一流程。一个 scheduler 同时只连接一个 policy 实例。
