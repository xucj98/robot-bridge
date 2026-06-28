#!/bin/bash
# test_pi0_offline_e2e.sh — Pi0 policy + x2robot_offline controller
#
# Runs full inference on recorded episodes and generates pred-vs-GT plots.
#
# 用法:
#   RB_POLICY_CONFIG=pick_sm2sm \
#   RB_POLICY_DIR=/path/to/checkpoint/ \
#   RB_DATASET_DIR=/path/to/dataset/ \
#   bash scripts/tests/test_pi0_offline_e2e.sh
#
# 必填环境变量:
#   RB_POLICY_CONFIG — openpi config 名 (e.g. pick_sm2sm)
#   RB_POLICY_DIR    — checkpoint 目录路径
#   RB_DATASET_DIR   — 离线数据集目录
#
# 可选环境变量:
#   RB_POLICY_PY  — openpi venv python (默认: ~/Projects/openpi/.venv/bin/python)
#   RB_BRIDGE_PY  — robot-bridge venv python (默认: ~/Projects/robot-bridge/.venv/bin/python)
#   RB_OUTPUT_DIR — 结果输出目录 (默认: logs/offline_test_results)
#   RB_POLICY_PORT — policy server 端口 (默认: 8000)
#   RB_ROBOT_PORT  — robot server 端口 (默认: 9000)

set -uo pipefail

if [ -z "${RB_POLICY_CONFIG:-}" ] || [ -z "${RB_POLICY_DIR:-}" ] || [ -z "${RB_DATASET_DIR:-}" ]; then
    echo "Error: RB_POLICY_CONFIG, RB_POLICY_DIR, and RB_DATASET_DIR are required"
    echo "Usage: RB_POLICY_CONFIG=pick_sm2sm RB_POLICY_DIR=/path/to/checkpoint RB_DATASET_DIR=/path/to/dataset bash $0"
    exit 1
fi

RB_POLICY_PY=${RB_POLICY_PY:-$HOME/Projects/openpi/.venv/bin/python}
RB_BRIDGE_PY=${RB_BRIDGE_PY:-$HOME/Projects/robot-bridge/.venv/bin/python}
RB_OUTPUT_DIR=${RB_OUTPUT_DIR:-logs/offline_test_results}
RB_POLICY_PORT=${RB_POLICY_PORT:-8000}
RB_ROBOT_PORT=${RB_ROBOT_PORT:-9000}

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

cleanup() {
    kill %1 %2 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== Pi0 Policy Server (config=$RB_POLICY_CONFIG, dir=$RB_POLICY_DIR) ==="
$RB_POLICY_PY "$SCRIPT_DIR/scripts/run_policy_server.py" \
    --config "$SCRIPT_DIR/configs/policy_backends/openpi.yaml" \
    --port $RB_POLICY_PORT \
    --overrides \
        params.policy_config=$RB_POLICY_CONFIG \
        params.policy_dir=$RB_POLICY_DIR &

echo "=== Offline Robot Server (dataset=$RB_DATASET_DIR, output=$RB_OUTPUT_DIR) ==="
$RB_BRIDGE_PY "$SCRIPT_DIR/scripts/run_robot_server.py" \
    --config "$SCRIPT_DIR/configs/robot_controllers/x2robot_offline.yaml" \
    --port $RB_ROBOT_PORT \
    --overrides \
        params.dataset_dir=$RB_DATASET_DIR \
        params.output_dir=$RB_OUTPUT_DIR &

echo "Waiting for servers to start (model loading may take 10-30s)..."
for i in $(seq 1 60); do
    if $RB_BRIDGE_PY -c "
from robot_bridge.transport.websocket import WebSocketClient
c = WebSocketClient(url='ws://localhost:$RB_POLICY_PORT', timeout=2)
c.close()
" 2>/dev/null; then
        echo "Policy server ready after ${i}s"
        break
    fi
    sleep 1
done

RB_SCHEDULER_CONFIG=${RB_SCHEDULER_CONFIG:-openpi_sm2sm_sync}

echo "=== Scheduler (offline, config=$RB_SCHEDULER_CONFIG, control_hz=20) ==="
$RB_BRIDGE_PY "$SCRIPT_DIR/scripts/run_scheduler.py" \
    --config "$SCRIPT_DIR/configs/scheduler/${RB_SCHEDULER_CONFIG}.yaml" \
    --policy-url ws://localhost:$RB_POLICY_PORT \
    --robot-url ws://localhost:$RB_ROBOT_PORT \
    --overrides \
        params.control_hz=20.0 \
        params.debug_iterations=0

echo "=== Done ==="
echo "Plots saved to: $RB_OUTPUT_DIR/"
