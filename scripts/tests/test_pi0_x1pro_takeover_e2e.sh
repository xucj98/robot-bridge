#!/bin/bash
# test_pi0_x1pro_takeover_e2e.sh — Pi0 + X1 Pro 主臂接管端到端测试
#
# 在 tmux 中启动 4 个 panel，分别运行 policy / slave / master / scheduler。
# 每个 panel 调用 scripts/server/ 下的 run 脚本，可单独或组合使用。
#
# 布局:
#   ┌──────────────────┬──────────────────┐
#   │ policy           │ x1pro (slave)    │
#   ├──────────────────┼──────────────────┤
#   │ x1pro master     │ scheduler        │
#   └──────────────────┴──────────────────┘
#
# 用法:
#   RB_POLICY_CONFIG=pick_sm2sm \
#   RB_POLICY_DIR=/path/to/checkpoint \
#   bash scripts/tests/test_pi0_x1pro_takeover_e2e.sh
#
# 必填环境变量:
#   RB_POLICY_CONFIG — openpi config 名 (e.g. pick_sm2sm)
#   RB_POLICY_DIR    — checkpoint 目录路径
#
# 可选环境变量 (带默认值):
#
#   Policy Server:
#     RB_POLICY_HOST   — 运行机器 (默认: 127.0.0.1)
#     RB_POLICY_USER   — SSH 用户 (HOST != 127.0.0.1 时需要)
#     RB_POLICY_PORT   — 监听端口 (默认: 8946)
#     RB_POLICY_PY     — venv python (默认: $HOME/Projects/openpi/.venv/bin/python)
#     RB_POLICY_REPO   — 代码目录 (默认: $HOME/Projects/robot-bridge)
#
#   Slave Server:
#     RB_ROBOT_HOST    — 运行机器 (默认: 127.0.0.1)
#     RB_ROBOT_USER    — SSH 用户 (默认: xr)
#     RB_ROBOT_PORT    — TCP 端口 (默认: 9946)
#     RB_ROBOT_UDP_PORT — UDP 端口 (默认: 9947)
#     RB_ROBOT_PY      — venv python (默认: $HOME/Projects/sdk_robot/.venv/bin/python3)
#     RB_ROBOT_REPO    — 代码目录 (默认: $HOME/Projects/robot-bridge)
#     RB_X2ROBOT_SDK_URL — SDK URL (默认: x2://127.0.0.1:50051)
#
#   Master Server:
#     RB_MASTER_HOST   — 运行机器 (默认: 127.0.0.1)
#     RB_MASTER_USER   — SSH 用户 (默认: xr)
#     RB_MASTER_PORT   — TCP 端口 (默认: 9948)
#     RB_MASTER_PY     — venv python (默认: $HOME/Projects/sdk_robot/.venv/bin/python3)
#     RB_MASTER_REPO   — 代码目录 (默认: $HOME/Projects/robot-bridge)
#     RB_MASTER_SDK_URL — SDK URL (默认: x2://127.0.0.1:50051)
#
#   Scheduler:
#     RB_SCHEDULER_HOST  — 运行机器 (默认: 127.0.0.1)
#     RB_SCHEDULER_USER  — SSH 用户 (HOST != 127.0.0.1 时需要)
#     RB_SCHEDULER_UDP_PORT — UDP 监听端口 (默认: 9950)
#     RB_SCHEDULER_CONFIG — 配置名 (默认: openpi_sm2sm_async_takeover)
#     RB_SCHEDULER_REPO  — 代码目录 (默认: $HOME/Projects/robot-bridge)
#     RB_BRIDGE_PY       — venv python (默认: $HOME/Projects/robot-bridge/.venv/bin/python)
#
# 注意: 如果 RB_SCHEDULER_HOST 指向远端机器，各 *_HOST 必须设为
#       scheduler 可达的 IP 地址，不能用 127.0.0.1。
#       停止所有服务: tmux kill-session -t takeover_e2e

set -uo pipefail

# --- 必填参数检查 ---
if [ -z "${RB_POLICY_CONFIG:-}" ] || [ -z "${RB_POLICY_DIR:-}" ]; then
    echo "Error: RB_POLICY_CONFIG and RB_POLICY_DIR are required"
    echo "Usage: RB_POLICY_CONFIG=pick_sm2sm RB_POLICY_DIR=/path/to/checkpoint bash $0"
    exit 1
fi

# --- 默认值 ---
# Policy Server
export RB_POLICY_HOST=${RB_POLICY_HOST:-127.0.0.1}
export RB_POLICY_USER=${RB_POLICY_USER:-}
export RB_POLICY_PORT=${RB_POLICY_PORT:-8946}
export RB_POLICY_PY=${RB_POLICY_PY:-\$HOME/Projects/openpi/.venv/bin/python}
export RB_POLICY_REPO=${RB_POLICY_REPO:-\$HOME/Projects/robot-bridge}

# Slave Server
export RB_ROBOT_HOST=${RB_ROBOT_HOST:-127.0.0.1}
export RB_ROBOT_USER=${RB_ROBOT_USER:-xr}
export RB_ROBOT_PORT=${RB_ROBOT_PORT:-9946}
export RB_ROBOT_UDP_PORT=${RB_ROBOT_UDP_PORT:-9947}
export RB_ROBOT_PY=${RB_ROBOT_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python3}
export RB_ROBOT_REPO=${RB_ROBOT_REPO:-\$HOME/Projects/robot-bridge}
export RB_X2ROBOT_SDK_URL=${RB_X2ROBOT_SDK_URL:-x2://127.0.0.1:50051}

# Master Server
export RB_MASTER_HOST=${RB_MASTER_HOST:-127.0.0.1}
export RB_MASTER_USER=${RB_MASTER_USER:-xr}
export RB_MASTER_PORT=${RB_MASTER_PORT:-9948}
export RB_MASTER_PY=${RB_MASTER_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python3}
export RB_MASTER_REPO=${RB_MASTER_REPO:-\$HOME/Projects/robot-bridge}
export RB_MASTER_SDK_URL=${RB_MASTER_SDK_URL:-x2://127.0.0.1:50051}

# Scheduler
export RB_SCHEDULER_HOST=${RB_SCHEDULER_HOST:-127.0.0.1}
export RB_SCHEDULER_USER=${RB_SCHEDULER_USER:-}
export RB_SCHEDULER_UDP_PORT=${RB_SCHEDULER_UDP_PORT:-9950}
export RB_SCHEDULER_CONFIG=${RB_SCHEDULER_CONFIG:-openpi_sm2sm_async_takeover}
export RB_SCHEDULER_REPO=${RB_SCHEDULER_REPO:-\$HOME/Projects/robot-bridge}
export RB_BRIDGE_PY=${RB_BRIDGE_PY:-\$HOME/Projects/robot-bridge/.venv/bin/python}

# --- 校验: scheduler 远端时, 各 HOST 不能是 127.0.0.1 ---
_is_remote_sched=false
if [ "$RB_SCHEDULER_HOST" != "127.0.0.1" ] && [ "$RB_SCHEDULER_HOST" != "localhost" ]; then
    _is_remote_sched=true
    for _h in "$RB_POLICY_HOST" "$RB_ROBOT_HOST" "$RB_MASTER_HOST"; do
        if [ "$_h" = "127.0.0.1" ] || [ "$_h" = "localhost" ]; then
            echo "WARNING: RB_SCHEDULER_HOST=$RB_SCHEDULER_HOST (remote) but a server HOST is 127.0.0.1."
            echo "         The scheduler cannot reach 127.0.0.1 on another machine."
            echo "         Set the *_HOST variables to the actual IP addresses."
            break
        fi
    done
fi

# --- 定位 run 脚本 ---
SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SERVER_DIR="$SCRIPT_DIR/scripts/server"

# --- tmux session ---
SESSION=takeover_e2e
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n takeover

# --- 创建 2x2 布局 ---
# Pane %0 (top-left): policy — already exists from new-session
# 使用 -F '#{pane_id}' 获取稳定的 pane ID (索引会在 split 后重编号)
SLAVE_PANE=$(tmux split-window -h -t "$SESSION:0" -P -F '#{pane_id}')       # top-right
MASTER_PANE=$(tmux split-window -v -t "$SESSION:0.0" -P -F '#{pane_id}')    # bottom-left
SCHED_PANE=$(tmux split-window -v -t "$SLAVE_PANE" -P -F '#{pane_id}')      # bottom-right

# --- 启动各 server ---
tmux send-keys -t "$SESSION:0.0" "bash $SERVER_DIR/run_policy_server.sh" Enter
tmux send-keys -t "$SLAVE_PANE" "bash $SERVER_DIR/run_x1pro_server.sh" Enter
tmux send-keys -t "$MASTER_PANE" "bash $SERVER_DIR/run_x1pro_master_server.sh" Enter

# 等待 server 启动后再启动 scheduler
sleep 2
tmux send-keys -t "$SCHED_PANE" "bash $SERVER_DIR/run_scheduler.sh" Enter

# --- 选中 scheduler pane 并 attach ---
tmux select-pane -t "$SCHED_PANE"
tmux attach -t "$SESSION"
