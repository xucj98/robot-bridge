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
# 手工 policy 的默认用法:
#   RB_OPENPI_POLICY_DIR=/path/to/checkpoint \
#   RB_POLICY_SSH=xr@192.168.31.51 \
#   RB_ROBOT_SSH=xr@192.168.31.174 \
#   RB_MASTER_SSH=xr@192.168.31.118 \
#   RB_SCHEDULER_SSH=xr@192.168.31.118 \
#   bash scripts/launch/x1pro_takeover.sh
#
# 已由 Policy Manager 部署 policy 的用法:
#   RB_POLICY_URL=ws://policy-host:port \
#   RB_ROBOT_SSH=xr@robot-host \
#   RB_MASTER_SSH=xr@master-host \
#   RB_SCHEDULER_SSH=xr@scheduler-host \
#   bash scripts/launch/x1pro_takeover.sh --skip-policy
#
# 默认路径需要:
#   RB_OPENPI_POLICY_DIR    — checkpoint 目录路径
#   RB_OPENPI_POLICY_CONFIG — openpi config 名（仅老 checkpoint 需要）
#   RB_POLICY_SSH           — policy server SSH target
#
# --skip-policy 路径需要:
#   RB_POLICY_URL           — 已就绪 Policy Manager child 的 ws:// 或 wss:// URL
#   不需要 RB_OPENPI_POLICY_DIR 或 RB_POLICY_SSH，也绝不探测或启动 policy 进程。
#
# 两种路径都需要:
#   RB_ROBOT_SSH            — slave server SSH target
#   RB_MASTER_SSH           — master server SSH target
#   RB_SCHEDULER_SSH        — scheduler SSH target
#
# 注意: 各机器上的 RB_* 端口/URL/SDK 等配置应在 .profile 中设置。
#       停止所有服务: tmux kill-session -t takeover_e2e

set -uo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/launch/x1pro_takeover.sh [--skip-policy]

  （默认）        启动手工配置的 policy / slave / master / scheduler。
  --skip-policy   使用已就绪的 Policy Manager policy；必须设置 RB_POLICY_URL，
                  不启动、探测或重启 policy 进程。
EOF
}

skip_policy=0
while (($#)); do
    case "$1" in
        --skip-policy) skip_policy=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

required_vars=(RB_ROBOT_SSH RB_MASTER_SSH RB_SCHEDULER_SSH)
if ((skip_policy)); then
    policy_url=${RB_POLICY_URL:-}
    if [[ -z "$policy_url" || "$policy_url" =~ [[:space:]] || ! $policy_url =~ ^wss?://.+$ ]]; then
        echo "Error: --skip-policy requires a nonempty ws:// or wss:// RB_POLICY_URL" >&2
        exit 2
    fi
else
    required_vars+=(RB_POLICY_SSH)
fi

for var in "${required_vars[@]}"; do
    if [ -z "${!var:-}" ]; then
        echo "Error: $var is required"
        exit 1
    fi
done

if ((skip_policy)); then
    # The inline assignment below deliberately refreshes the selected PM URL
    # in the new scheduler pane even when an unrelated tmux server has an old
    # global environment.  %q keeps the shell command safe as typed by tmux.
    printf -v policy_url_shell '%q' "$policy_url"
else
    export RB_OPENPI_POLICY_CONFIG RB_OPENPI_POLICY_DIR RB_POLICY_SSH
fi
export RB_ROBOT_SSH RB_MASTER_SSH RB_SCHEDULER_SSH

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
SERVER_DIR="$SCRIPT_DIR/scripts/remote_server"

SESSION=takeover_e2e
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n takeover

SLAVE_PANE=$(tmux split-window -h -t "$SESSION:0" -P -F '#{pane_id}')
MASTER_PANE=$(tmux split-window -v -t "$SESSION:0.0" -P -F '#{pane_id}')
SCHED_PANE=$(tmux split-window -v -t "$SLAVE_PANE" -P -F '#{pane_id}')

if ((skip_policy)); then
    tmux send-keys -t "$SESSION:0.0" \
        "echo '[skip] --skip-policy: using an already-ready external Policy Manager policy; no policy process was started'" Enter
else
    tmux send-keys -t "$SESSION:0.0" "bash $SERVER_DIR/run_policy_server.sh" Enter
fi
tmux send-keys -t "$SLAVE_PANE" "bash $SERVER_DIR/run_x1pro_server.sh" Enter
tmux send-keys -t "$MASTER_PANE" "bash $SERVER_DIR/run_x1pro_master_server.sh" Enter
sleep 2
if ((skip_policy)); then
    tmux send-keys -t "$SCHED_PANE" \
        "RB_POLICY_URL=$policy_url_shell bash $SERVER_DIR/run_scheduler.sh configs/scheduler/openpi_takeover.yaml" Enter
else
    tmux send-keys -t "$SCHED_PANE" "bash $SERVER_DIR/run_scheduler.sh configs/scheduler/openpi_takeover.yaml" Enter
fi

tmux select-pane -t "$SCHED_PANE"
tmux attach -t "$SESSION"
