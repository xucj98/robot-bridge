#!/bin/bash
# test_pi0_offline_e2e.sh — Pi0 policy + x2robot_offline controller
#
# Runs full inference on recorded episodes and generates pred-vs-GT plots.
#
# 用法:
#   OPENPI_PY=/path/to/openpi/.venv/bin/python \
#   X2ROBOT_SDK_PY=/path/to/sdk_robot/.venv/bin/python3 \
#   POLICY_CONFIG=pick_sm2sm \
#   POLICY_DIR=/path/to/checkpoint/ \
#   DATASET_DIR=/path/to/dataset/ \
#   OUTPUT_DIR=logs/offline_test_results \
#   bash scripts/tests/test_pi0_offline_e2e.sh
#
# 必填环境变量:
#   POLICY_CONFIG — openpi config 名 (e.g. pick_sm2sm)
#   POLICY_DIR    — checkpoint 目录路径
#   DATASET_DIR   — 离线数据集目录
#
# 可选环境变量:
#   OPENPI_PY       — openpi venv 的 python (默认: python3)
#   X2ROBOT_SDK_PY  — x2robot sdk venv 的 python (默认: python3)
#   BRIDGE_PY       — robot-bridge venv 的 python (默认: python3)
#   OUTPUT_DIR      — 结果输出目录 (默认: logs/offline_test_results)
#   PORT_POLICY     — policy server 端口 (默认: 8000)
#   PORT_ROBOT      — robot server 端口 (默认: 9000)

set -uo pipefail

if [ -z "${POLICY_CONFIG:-}" ] || [ -z "${POLICY_DIR:-}" ] || [ -z "${DATASET_DIR:-}" ]; then
    echo "Error: POLICY_CONFIG, POLICY_DIR, and DATASET_DIR are required"
    echo "Usage: POLICY_CONFIG=pick_sm2sm POLICY_DIR=/path/to/checkpoint DATASET_DIR=/path/to/dataset bash $0"
    exit 1
fi

BRIDGE_PY=${BRIDGE_PY:-python3}
OPENPI_PY=${OPENPI_PY:-python3}
X2ROBOT_SDK_PY=${X2ROBOT_SDK_PY:-python3}
OUTPUT_DIR=${OUTPUT_DIR:-logs/offline_test_results}
PORT_POLICY=${PORT_POLICY:-8000}
PORT_ROBOT=${PORT_ROBOT:-9000}

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

cleanup() {
    kill %1 %2 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== Pi0 Policy Server (config=$POLICY_CONFIG, dir=$POLICY_DIR) ==="
$OPENPI_PY "$SCRIPT_DIR/scripts/run_policy_server.py" \
    --config "$SCRIPT_DIR/configs/policy_backends/openpi.yaml" \
    --port $PORT_POLICY \
    --overrides \
        params.policy_config=$POLICY_CONFIG \
        params.policy_dir=$POLICY_DIR &

echo "=== Offline Robot Server (dataset=$DATASET_DIR, output=$OUTPUT_DIR) ==="
$X2ROBOT_SDK_PY "$SCRIPT_DIR/scripts/run_robot_server.py" \
    --config "$SCRIPT_DIR/configs/robot_controllers/x2robot_offline.yaml" \
    --port $PORT_ROBOT \
    --overrides \
        params.dataset_dir=$DATASET_DIR \
        params.output_dir=$OUTPUT_DIR &

echo "Waiting for servers to start (model loading may take 10-30s)..."
for i in $(seq 1 60); do
    if $OPENPI_PY -c "
from robot_bridge.transport.websocket import WebSocketClient
c = WebSocketClient(url='ws://localhost:$PORT_POLICY', timeout=2)
c.close()
" 2>/dev/null; then
        echo "Policy server ready after ${i}s"
        break
    fi
    sleep 1
done

echo "=== Scheduler (offline, control_hz=20) ==="
$BRIDGE_PY "$SCRIPT_DIR/scripts/run_scheduler.py" \
    --config "$SCRIPT_DIR/configs/scheduler/openpi_sm2sm_sync.yaml" \
    --policy-url ws://localhost:$PORT_POLICY \
    --robot-url ws://localhost:$PORT_ROBOT \
    --overrides \
        params.control_hz=20.0 \
        params.debug_iterations=0

echo "=== Done ==="
echo "Plots saved to: $OUTPUT_DIR/"
