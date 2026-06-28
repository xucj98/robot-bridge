#!/bin/bash
# test_pi0_x1pro_e2e.sh — Pi0 policy + X1 Pro 真机端到端测试
#
# 在 tmux 中启动 3 个 panel，分别运行 policy server / robot server / scheduler。
# Policy 和 Robot 可跑在本地或远端（ssh），Scheduler 固定本地。
#
# 布局:
#   ┌──────────────────┬──────────────────┐
#   │ policy           │ robot            │
#   ├──────────────────┴──────────────────┤
#   │ scheduler                           │
#   └─────────────────────────────────────┘
#
# 环境变量:
#   Policy Server:
#     RB_POLICY_CONFIG
#     RB_POLICY_DIR  
#
#     RB_POLICY_HOST  — 运行机器, (默认: 127.0.0.1)
#     RB_POLICY_USER  — 用户名, (默认: 空)
#     RB_POLICY_PORT  — 监听端口 (默认: 8946)
#     RB_POLICY_PY    — venv python (默认: ~/Projects/openpi/.venv/bin/python)
#     RB_POLICY_REPO  — 代码目录 (默认: ~/Projects/robot-bridge)
#
#   Robot Server:
#     RB_ROBOT_HOST   — 运行机器, (默认: 127.0.0.1)
#     RB_ROBOT_USER  — 用户名, (默认: xr)
#     RB_ROBOT_PORT   — 监听端口 (默认: 9946)
#     RB_ROBOT_PY     — venv python (默认: ~/Projects/sdk_robot/.venv/bin/python3)
#     RB_ROBOT_REPO   — 代码目录 (默认: ~/Projects/robot-bridge)
#
#     RB_X2ROBOT_SDK_URL — 自变量的 SDK URL (默认: x2://127.0.0.1:50051)
#
#   Scheduler (本地):
#     RB_BRIDGE_PY    — venv python (默认: ~/Projects/robot-bridge/.venv/bin/python)
#     RB_SCHEDULER_REPO — 代码目录 (默认: ~/Projects/robot-bridge)
#

set -uo pipefail

# --- 解析参数 ---
if [ -z "${RB_POLICY_CONFIG:-}" ] || [ -z "${RB_POLICY_DIR:-}" ]; then
    echo "Error: RB_POLICY_CONFIG and RB_POLICY_DIR are required"
    exit 1
fi

# --- Policy Server ---
RB_POLICY_HOST=${RB_POLICY_HOST:-127.0.0.1}
RB_POLICY_USER=${RB_POLICY_USER:-}
RB_POLICY_PORT=${RB_POLICY_PORT:-8946}
RB_POLICY_PY=${RB_POLICY_PY:-\$HOME/Projects/openpi/.venv/bin/python}
RB_POLICY_REPO=${RB_POLICY_REPO:-\$HOME/Projects/robot-bridge}

# --- Robot Server ---
RB_ROBOT_HOST=${RB_ROBOT_HOST:-127.0.0.1}
RB_ROBOT_USER=${RB_ROBOT_USER:-xr}
RB_ROBOT_PORT=${RB_ROBOT_PORT:-9946}
RB_ROBOT_PY=${RB_ROBOT_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python3}
RB_ROBOT_REPO=${RB_ROBOT_REPO:-\$HOME/Projects/robot-bridge}
RB_X2ROBOT_SDK_URL=${RB_X2ROBOT_SDK_URL:-x2://127.0.0.1:50051}

# --- Scheduler (本地) ---
RB_BRIDGE_PY=${RB_BRIDGE_PY:-\$HOME/Projects/robot-bridge/.venv/bin/python}
RB_SCHEDULER_REPO=${RB_SCHEDULER_REPO:-\$HOME/Projects/robot-bridge}

# --- tmux ---
SESSION=pi0_e2e

# --- 推导 ws URL ---
POLICY_URL="ws://$RB_POLICY_HOST:$RB_POLICY_PORT"
ROBOT_URL="ws://$RB_ROBOT_HOST:$RB_ROBOT_PORT"

# --- 辅助函数: 在 panel 中执行命令 (本地或 ssh) ---
run_in_pane() {
    local host=$1
    local user=$2
    local cmd=$3

    if [ "$host" = "127.0.0.1" ]; then
        tmux send-keys -t "$SESSION" "$cmd" Enter
    else
        tmux send-keys -t "$SESSION" "ssh $user@$host" Enter
        sleep 1
        tmux send-keys -t "$SESSION" "$cmd" Enter
    fi
}

# --- 创建 tmux session ---
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n e2e

# --- Pane 0: Policy Server (左上) ---
POLICY_CMD="cd $RB_POLICY_REPO && $RB_POLICY_PY scripts/run_policy_server.py \
    --config configs/policy_backends/openpi.yaml \
    --port $RB_POLICY_PORT \
    --overrides \
        params.policy_config=$RB_POLICY_CONFIG \
        params.policy_dir=$RB_POLICY_DIR"
run_in_pane "$RB_POLICY_HOST" "$RB_POLICY_USER" "$POLICY_CMD"

# --- 竖切: 上=policy, 下=scheduler (全宽) ---
# 记住下方 pane 的 ID, 之后再切回发 scheduler 命令
tmux split-window -v -t "$SESSION:0"
SCHED_PANE=$(tmux display-message -p -t "$SESSION" '#{pane_id}')

# --- 横切上方: 左=policy, 右=robot ---
tmux select-pane -t "$SESSION:0.0"
tmux split-window -h -t "$SESSION:0.0"

# --- Robot Server (右上) ---
ROBOT_CMD="cd $RB_ROBOT_REPO && $RB_ROBOT_PY scripts/run_robot_server.py \
    --config configs/robot_controllers/x1pro.yaml \
    --port $RB_ROBOT_PORT \
    --overrides \
        params.sdk_url=$RB_X2ROBOT_SDK_URL"
run_in_pane "$RB_ROBOT_HOST" "$RB_ROBOT_USER" "$ROBOT_CMD"

RB_SCHEDULER_CONFIG=${RB_SCHEDULER_CONFIG:-openpi_sm2sm_sync}

# --- Scheduler (下方全宽, 本地) ---
tmux select-pane -t "$SCHED_PANE"
SCHEDULER_CMD="cd $RB_SCHEDULER_REPO && $RB_BRIDGE_PY scripts/run_scheduler.py \
    --config configs/scheduler/${RB_SCHEDULER_CONFIG}.yaml \
    --policy-url $POLICY_URL \
    --robot-url $ROBOT_URL \
    --overrides params.debug_iterations=0"
tmux send-keys -t "$SESSION" "$SCHEDULER_CMD" Enter

# --- Attach ---
tmux attach -t "$SESSION"
