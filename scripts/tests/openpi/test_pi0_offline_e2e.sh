#!/bin/bash
# test_pi0_offline_e2e.sh — Pi0 policy + x2robot_offline controller
#
# Runs full inference on recorded episodes and generates pred-vs-GT
# plots + metrics.json.  The policy config is loaded from the
# checkpoint metadata — only the checkpoint dir is needed.
#
# 在 tmux 中启动 3 个 panel:
#   ┌──────────────────┬──────────────────┐
#   │ policy           │ offline robot    │
#   ├──────────────────┴──────────────────┤
#   │ scheduler                           │
#   └─────────────────────────────────────┘
#
# 用法:
#   RB_PY=/path/to/python \
#   RB_OPENPI_POLICY_DIR=/path/to/checkpoint \
#   RB_X2ROBOT_OFFLINE_DATASET_DIR=/path/to/dataset \
#   bash scripts/tests/openpi/test_pi0_offline_e2e.sh [scheduler overrides...]
#
# 额外参数会透传给 scheduler 的 --overrides, 例如:
#   bash ... params.master_source=last_infer params.phase_source=last_infer params.mode=async

export RB_LOG_LEVEL=${RB_LOG_LEVEL:-DEBUG}

set -uo pipefail

if [ -z "${RB_OPENPI_POLICY_DIR:-}" ] || [ -z "${RB_X2ROBOT_OFFLINE_DATASET_DIR:-}" ]; then
    echo "Error: RB_OPENPI_POLICY_DIR and RB_X2ROBOT_OFFLINE_DATASET_DIR are required"
    exit 1
fi

RB_PY=${RB_PY:-$HOME/Projects/openpi/.venv/bin/python}
POLICY_PORT=${RB_POLICY_PORT:-8010}
ROBOT_PORT=${RB_ROBOT_PORT:-9010}
SCHED_OVERRIDES="$*"

cd "$(dirname "$0")/../../.."

SESSION=pi0_offline_e2e
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n e2e

SCHED_PANE=$(tmux split-window -v -t "$SESSION:0" -P -F '#{pane_id}')
ROBOT_PANE=$(tmux split-window -h -t "$SESSION:0.0" -P -F '#{pane_id}')

# Env vars are inlined into the pane commands: tmux panes inherit the
# tmux *server's* environment, so on a machine with a long-lived tmux
# server the caller's exported RB_* values would be silently replaced
# by stale ones from whenever that server started.  Optional vars are
# only included when set — an empty value would be YAML-parsed to None
# and override the config default.
POLICY_ENV="RB_LOG_LEVEL=$RB_LOG_LEVEL RB_OPENPI_POLICY_DIR=$RB_OPENPI_POLICY_DIR"
if [ -n "${RB_OPENPI_POLICY_CONFIG:-}" ]; then
    POLICY_ENV="$POLICY_ENV RB_OPENPI_POLICY_CONFIG=$RB_OPENPI_POLICY_CONFIG"
fi
ROBOT_ENV="RB_LOG_LEVEL=$RB_LOG_LEVEL RB_X2ROBOT_OFFLINE_DATASET_DIR=$RB_X2ROBOT_OFFLINE_DATASET_DIR"
if [ -n "${RB_X2ROBOT_OFFLINE_NUM_EPISODES:-}" ]; then
    ROBOT_ENV="$ROBOT_ENV RB_X2ROBOT_OFFLINE_NUM_EPISODES=$RB_X2ROBOT_OFFLINE_NUM_EPISODES"
fi
if [ -n "${RB_X2ROBOT_OFFLINE_OUTPUT_DIR:-}" ]; then
    ROBOT_ENV="$ROBOT_ENV RB_X2ROBOT_OFFLINE_OUTPUT_DIR=$RB_X2ROBOT_OFFLINE_OUTPUT_DIR"
fi

tmux send-keys -t "$SESSION:0.0" \
    "echo '=== Pi0 Policy Server (dir=$RB_OPENPI_POLICY_DIR) ==='; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $POLICY_ENV $RB_PY scripts/run_policy_server.py --config configs/policy_backends/openpi.yaml --port $POLICY_PORT" Enter

tmux send-keys -t "$ROBOT_PANE" \
    "echo '=== Offline Robot Server (dataset=$RB_X2ROBOT_OFFLINE_DATASET_DIR) ==='; $ROBOT_ENV $RB_PY scripts/run_robot_server.py --config configs/robot_controllers/x2robot_offline.yaml --port $ROBOT_PORT" Enter

# Start the scheduler only once both servers are listening: a cold
# checkpoint load takes ~30s on a SATA SSD (6 GiB @ ~300 MB/s), which
# would exhaust the scheduler's connect-retry budget.  That budget
# stays at its default — 30s without a listening server at runtime
# means something is actually wrong.
tmux send-keys -t "$SCHED_PANE" \
    "echo '=== Scheduler (openpi_offline ${SCHED_OVERRIDES:-defaults}) ==='; echo 'Waiting for policy ($POLICY_PORT) and robot ($ROBOT_PORT) servers...'; for i in \$(seq 1 120); do nc -z localhost $POLICY_PORT && nc -z localhost $ROBOT_PORT && break; sleep 1; done; RB_LOG_LEVEL=$RB_LOG_LEVEL $RB_PY scripts/run_scheduler.py --config configs/scheduler/openpi_offline.yaml --policy-url ws://localhost:$POLICY_PORT --robot-url ws://localhost:$ROBOT_PORT --overrides $SCHED_OVERRIDES" Enter

tmux select-pane -t "$SCHED_PANE"
tmux attach -t "$SESSION"
