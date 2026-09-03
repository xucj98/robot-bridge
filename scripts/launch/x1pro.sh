#!/bin/bash
# x1pro.sh — 启动 Pi0 + X1 Pro 自主运行整套系统（policy/从臂/scheduler）
#
# 在 tmux 中启动 3 个 panel，分别调用 run 脚本启动各 server。
# 每台机器应有自己的 RB_* 环境变量（在 .profile 中配置）。
#
# 布局:
#   ┌──────────────────┬──────────────────┐
#   │ policy           │ robot            │
#   ├──────────────────┴──────────────────┤
#   │ scheduler                           │
#   └─────────────────────────────────────┘
#
# 用法:
#
#   RB_POLICY_SSH=user@policy.host \
#   RB_ROBOT_SSH=xr@192.168.31.174 \
#   RB_SCHEDULER_SSH=xr@192.168.31.51 \
#   bash scripts/launch/x1pro.sh
#
# 注意: 各机器上的 RB_* 端口/URL/SDK 等配置应在 .profile 中设置。
# 可选:
#   RB_POLICY_BACKEND_CONFIG — policy backend 配置
#   RB_SCHEDULER_CONFIG      — scheduler 配置

set -uo pipefail

for var in RB_POLICY_SSH RB_ROBOT_SSH RB_SCHEDULER_SSH; do
    if [ -z "${!var:-}" ]; then
        echo "Error: $var is required"
        exit 1
    fi
done

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SERVER_DIR="$SCRIPT_DIR/scripts/remote_server"
POLICY_BACKEND_CONFIG=${RB_POLICY_BACKEND_CONFIG:-configs/policy_backends/openpi.yaml}
SCHEDULER_CONFIG=${RB_SCHEDULER_CONFIG:-configs/scheduler/openpi.yaml}

SESSION=pi0_e2e
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n e2e

SCHED_PANE=$(tmux split-window -v -t "$SESSION:0" -P -F '#{pane_id}')
ROBOT_PANE=$(tmux split-window -h -t "$SESSION:0.0" -P -F '#{pane_id}')

tmux send-keys -t "$SESSION:0.0" \
    "bash $SERVER_DIR/run_policy_server.sh $POLICY_BACKEND_CONFIG" Enter
tmux send-keys -t "$ROBOT_PANE" "bash $SERVER_DIR/run_x1pro_server.sh" Enter
sleep 2
tmux send-keys -t "$SCHED_PANE" \
    "bash $SERVER_DIR/run_scheduler.sh $SCHEDULER_CONFIG" Enter

tmux select-pane -t "$SCHED_PANE"
tmux attach -t "$SESSION"
