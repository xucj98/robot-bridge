#!/bin/bash
# x1pro_takeover.sh — 启动 Pi0 + X1 Pro 接管整套系统（policy/从臂/主臂/scheduler）
#
# 在 tmux 中启动 4 个 panel，分别调用 run 脚本启动各 server。
# 每台机器应有自己的 RB_* 环境变量（在 .profile 中配置）。
#
# 布局:
#   ┌──────────────────┬──────────────────┐
#   │ policy           │ x1pro (slave)    │
#   ├──────────────────┼──────────────────┤
#   │ x1pro master     │ scheduler        │
#   └──────────────────┴──────────────────┘
#
# 用法:
#   RB_POLICY_SSH=xr@192.168.31.51 \
#   RB_ROBOT_SSH=xr@192.168.31.174 \
#   RB_MASTER_SSH=xr@192.168.31.118 \
#   RB_SCHEDULER_SSH=xr@192.168.31.118 \
#   bash scripts/launch/x1pro_takeover.sh
#
# 可选环境变量:
#   RB_POLICY_BACKEND_CONFIG — policy backend 配置
#   RB_SCHEDULER_CONFIG      — takeover scheduler 配置
#   RB_OPENPI_POLICY_DIR    — 默认 backend 使用的 checkpoint 目录
#   RB_OPENPI_POLICY_CONFIG — openpi config 名（仅老 checkpoint 需要）
#   RB_POLICY_SSH           — policy server SSH target
#   RB_ROBOT_SSH            — slave server SSH target
#   RB_MASTER_SSH           — master server SSH target
#   RB_SCHEDULER_SSH        — scheduler SSH target
#
# 注意: 各机器上的 RB_* 端口/URL/SDK 等配置应在 .profile 中设置。
#       停止所有服务: tmux kill-session -t takeover_e2e

set -uo pipefail

for var in RB_POLICY_SSH RB_ROBOT_SSH RB_MASTER_SSH RB_SCHEDULER_SSH; do
    if [ -z "${!var:-}" ]; then
        echo "Error: $var is required"
        exit 1
    fi
done

export RB_OPENPI_POLICY_CONFIG RB_OPENPI_POLICY_DIR
export RB_POLICY_SSH RB_ROBOT_SSH RB_MASTER_SSH RB_SCHEDULER_SSH

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SERVER_DIR="$SCRIPT_DIR/scripts/remote_server"
POLICY_BACKEND_CONFIG=${RB_POLICY_BACKEND_CONFIG:-configs/policy_backends/openpi.yaml}
SCHEDULER_CONFIG=${RB_SCHEDULER_CONFIG:-configs/scheduler/openpi_takeover.yaml}

SESSION=takeover_e2e
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n takeover

SLAVE_PANE=$(tmux split-window -h -t "$SESSION:0" -P -F '#{pane_id}')
MASTER_PANE=$(tmux split-window -v -t "$SESSION:0.0" -P -F '#{pane_id}')
SCHED_PANE=$(tmux split-window -v -t "$SLAVE_PANE" -P -F '#{pane_id}')

tmux send-keys -t "$SESSION:0.0" \
    "bash $SERVER_DIR/run_policy_server.sh $POLICY_BACKEND_CONFIG" Enter
tmux send-keys -t "$SLAVE_PANE" "bash $SERVER_DIR/run_x1pro_server.sh" Enter
tmux send-keys -t "$MASTER_PANE" "bash $SERVER_DIR/run_x1pro_master_server.sh" Enter
sleep 2
tmux send-keys -t "$SCHED_PANE" \
    "bash $SERVER_DIR/run_scheduler.sh $SCHEDULER_CONFIG" Enter

tmux select-pane -t "$SCHED_PANE"
tmux attach -t "$SESSION"
