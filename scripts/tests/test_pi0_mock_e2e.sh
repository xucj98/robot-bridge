#!/bin/bash
# test_pi0_mock_e2e.sh — Pi0 policy + mock robot 测试
#
# 需要真实 Pi0 模型和 GPU，但不需要真实机器人。
#
# 用法:
#   RB_POLICY_CONFIG=pick_sm2sm \
#   RB_POLICY_DIR=/path/to/checkpoint/ \
#   bash scripts/tests/test_pi0_mock_e2e.sh
#
# 必填环境变量:
#   RB_POLICY_CONFIG — openpi config 名 (e.g. pick_sm2sm)
#   RB_POLICY_DIR    — checkpoint 目录路径
#
# 可选环境变量:
#   RB_POLICY_PY    — openpi venv python (默认: ~/Projects/openpi/.venv/bin/python)
#   RB_BRIDGE_PY    — robot-bridge venv python (默认: ~/Projects/robot-bridge/.venv/bin/python)
#   RB_POLICY_PORT  — policy server 端口 (默认: 8000)
#   RB_ROBOT_PORT   — robot server 端口 (默认: 9000)

set -uo pipefail

if [ -z "${RB_POLICY_CONFIG:-}" ] || [ -z "${RB_POLICY_DIR:-}" ]; then
    echo "Error: RB_POLICY_CONFIG and RB_POLICY_DIR are required"
    echo "Usage: RB_POLICY_CONFIG=pick_sm2sm RB_POLICY_DIR=/path/to/checkpoint bash $0"
    exit 1
fi

RB_POLICY_PY=${RB_POLICY_PY:-$HOME/Projects/openpi/.venv/bin/python}
RB_BRIDGE_PY=${RB_BRIDGE_PY:-$HOME/Projects/robot-bridge/.venv/bin/python}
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
PID1=$!

echo "=== Mock Robot Server ==="
$RB_BRIDGE_PY "$SCRIPT_DIR/scripts/run_robot_server.py" \
    --config "$SCRIPT_DIR/configs/robot_controllers/mock.yaml" \
    --port $RB_ROBOT_PORT &
PID2=$!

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

echo "=== Scheduler (3 iterations) ==="
$RB_BRIDGE_PY "$SCRIPT_DIR/scripts/run_scheduler.py" \
    --config "$SCRIPT_DIR/configs/scheduler/openpi_sm2sm_sync.yaml" \
    --policy-url ws://localhost:$RB_POLICY_PORT \
    --robot-url ws://localhost:$RB_ROBOT_PORT \
    --overrides params.debug_iterations=3

echo "=== Done ==="
