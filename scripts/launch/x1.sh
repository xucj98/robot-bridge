#!/bin/bash
# x1.sh — 启动 Pi0 + X1 (turtle2) 自主运行整套系统（policy/robot/scheduler）
#
# 在 tmux 中启动 3 个 panel，分别调用 run 脚本启动各 server。
# 每台机器应有自己的 RB_* 环境变量（在 ~/.robot_bridge_env.sh 中配置）。
#
# 布局（同 x1pro.sh）:
#   ┌──────────────────┬──────────────────┐
#   │ policy           │ robot            │
#   ├──────────────────┴──────────────────┤
#   │ scheduler                           │
#   └─────────────────────────────────────┘
#
# 与 x1pro.sh 的区别:
#   - robot server 跑在 x1 的 docker 容器内（run_x1_server.sh 处理，
#     前置：先在 x1 主系统 UI 把机器人切到从模式）
#   - scheduler 默认在本机 pane 里直接跑（x1 没有单独的 scheduler 机）；
#     设 RB_SCHEDULER_SSH 则与 x1pro 一样走远端
#   - policy panel 可选：不设 RB_POLICY_SSH 时假定 RB_POLICY_URL 上
#     已有 server 在跑（手动或 policy-manager 启动的）
#
# 用法（RB_* 建议长期配置在 ~/.robot_bridge_env.sh）:
#
#   RB_ROBOT_SSH=arm@192.168.31.206 \
#   RB_ROBOT_URL=ws://192.168.31.206:9946 \
#   RB_POLICY_URL=ws://192.168.31.51:8946 \
#   bash scripts/launch/x1.sh
#
# 停止: tmux kill-session -t x1_e2e 只断开本机 pane；远端 server 活在
#       各自机器的 tmux 里（rb_robot / rb_policy），重跑 run 脚本
#       reattach 后 Ctrl-C 停。

set -uo pipefail

for var in RB_ROBOT_SSH RB_ROBOT_URL RB_POLICY_URL; do
    if [ -z "${!var:-}" ]; then
        echo "Error: $var is required"
        exit 1
    fi
done

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SERVER_DIR="$SCRIPT_DIR/scripts/remote_server"
SCHED_CONFIG=configs/scheduler/openpi_x1.yaml

SESSION=x1_e2e
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n e2e

SCHED_PANE=$(tmux split-window -v -t "$SESSION:0" -P -F '#{pane_id}')
ROBOT_PANE=$(tmux split-window -h -t "$SESSION:0.0" -P -F '#{pane_id}')

if [ -n "${RB_POLICY_SSH:-}" ]; then
    tmux send-keys -t "$SESSION:0.0" "bash $SERVER_DIR/run_policy_server.sh" Enter
else
    tmux send-keys -t "$SESSION:0.0" \
        "echo '[skip] RB_POLICY_SSH 未设置 — 假定 $RB_POLICY_URL 已有 policy server 在跑'" Enter
fi
tmux send-keys -t "$ROBOT_PANE" "bash $SERVER_DIR/run_x1_server.sh" Enter
sleep 2

if [ -n "${RB_SCHEDULER_SSH:-}" ]; then
    # run_scheduler.sh 的远端命令无条件引用 RB_MASTER_URL；x1 没有主臂，
    # openpi scheduler 会忽略它，给个占位值防 set -u 报错。
    export RB_MASTER_URL="${RB_MASTER_URL:-ws://127.0.0.1:9948}"
    tmux send-keys -t "$SCHED_PANE" "bash $SERVER_DIR/run_scheduler.sh $SCHED_CONFIG" Enter
else
    tmux send-keys -t "$SCHED_PANE" \
        "cd $SCRIPT_DIR && ${RB_PY:-$SCRIPT_DIR/.venv/bin/python} scripts/run_scheduler.py --config $SCHED_CONFIG --policy-url $RB_POLICY_URL --robot-url $RB_ROBOT_URL --control-port ${RB_CONTROL_PORT:-8088}" Enter
fi

tmux select-pane -t "$SCHED_PANE"
if [ -t 0 ]; then
    exec tmux attach -t "$SESSION"
else
    echo "[tmux] session '$SESSION' started (no tty; attach with: tmux attach -t $SESSION)"
fi
