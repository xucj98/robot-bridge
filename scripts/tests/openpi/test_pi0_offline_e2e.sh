#!/bin/bash
# test_pi0_offline_e2e.sh — Pi0 policy + x2robot_offline controller
#
# Runs full inference on recorded episodes and generates pred-vs-GT plots.
#
# 在 tmux 中启动 3 个 panel:
#   ┌──────────────────┬──────────────────┐
#   │ policy           │ offline robot    │
#   ├──────────────────┴──────────────────┤
#   │ scheduler                           │
#   └─────────────────────────────────────┘
#
# 用法:
#   RB_POLICY_PY=/path/to/python/for/policy \
#   RB_OPENPI_POLICY_CONFIG=config-name \
#   RB_OPENPI_POLICY_DIR=/path/to/checkpoint \
#   RB_X2ROBOT_OFFLINE_DATASET_DIR=/path/to/dataset \
#   bash scripts/tests/openpi/test_pi0_offline_e2e.sh

export RB_LOG_LEVEL=${RB_LOG_LEVEL:-DEBUG}

set -uo pipefail

if [ -z "${RB_OPENPI_POLICY_CONFIG:-}" ] || [ -z "${RB_OPENPI_POLICY_DIR:-}" ] || [ -z "${RB_X2ROBOT_OFFLINE_DATASET_DIR:-}" ]; then
    echo "Error: RB_OPENPI_POLICY_CONFIG, RB_OPENPI_POLICY_DIR, and RB_X2ROBOT_OFFLINE_DATASET_DIR are required"
    exit 1
fi

RB_POLICY_PY=${RB_POLICY_PY:-$HOME/Projects/openpi/.venv/bin/python}

cd "$(dirname "$0")/../../.."

SESSION=pi0_offline_e2e
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n e2e

SCHED_PANE=$(tmux split-window -v -t "$SESSION:0" -P -F '#{pane_id}')
ROBOT_PANE=$(tmux split-window -h -t "$SESSION:0.0" -P -F '#{pane_id}')

tmux send-keys -t "$SESSION:0.0" \
    "echo '=== Pi0 Policy Server (config=$RB_OPENPI_POLICY_CONFIG) ==='; CUDA_VISIBLE_DEVICES=0 $RB_POLICY_PY scripts/run_policy_server.py --config configs/policy_backends/openpi.yaml --port 8000" Enter

tmux send-keys -t "$ROBOT_PANE" \
    "echo '=== Offline Robot Server (dataset=$RB_X2ROBOT_OFFLINE_DATASET_DIR) ==='; .venv/bin/python scripts/run_robot_server.py --config configs/robot_controllers/x2robot_offline.yaml --port 9000" Enter

sleep 2
tmux send-keys -t "$SCHED_PANE" \
    "echo '=== Scheduler (offline, control_hz=20) ==='; .venv/bin/python scripts/run_scheduler.py --config configs/scheduler/openpi_sm2sm_sync.yaml --policy-url ws://localhost:8000 --robot-url ws://localhost:9000 --overrides params.control_hz=20.0 params.debug_iterations=0" Enter

tmux select-pane -t "$SCHED_PANE"
tmux attach -t "$SESSION"
