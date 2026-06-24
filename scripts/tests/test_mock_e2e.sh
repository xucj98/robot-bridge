#!/bin/bash
# test_mock_e2e.sh — 全 mock 链路测试
#
# 不需要真实机器人或 GPU，任何装了 robot-bridge 的环境可跑。
#
# 用法:
#   bash scripts/tests/test_mock_e2e.sh
#
# 可选环境变量:
#   OPENPI_PY       — openpi venv 的 python (默认: python3)
#   X2ROBOT_SDK_PY  — x2robot sdk venv 的 python (默认: python3)
#   BRIDGE_PY       — robot-bridge venv 的 python (默认: python3)
#   PORT_POLICY     — policy server 端口 (默认: 8000)
#   PORT_ROBOT      — robot server 端口 (默认: 9000)

set -uo pipefail

BRIDGE_PY=${BRIDGE_PY:-python3}
OPENPI_PY=${OPENPI_PY:-python3}
X2ROBOT_SDK_PY=${X2ROBOT_SDK_PY:-python3}
PORT_POLICY=${PORT_POLICY:-8000}
PORT_ROBOT=${PORT_ROBOT:-9000}

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

cleanup() {
    kill %1 %2 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== Mock Policy Server ==="
$OPENPI_PY "$SCRIPT_DIR/scripts/run_policy_server.py" \
    --config "$SCRIPT_DIR/configs/policy_backends/mock.yaml" \
    --port $PORT_POLICY &
PID1=$!

echo "=== Mock Robot Server ==="
$X2ROBOT_SDK_PY "$SCRIPT_DIR/scripts/run_robot_server.py" \
    --config "$SCRIPT_DIR/configs/robot_controllers/mock.yaml" \
    --port $PORT_ROBOT &
PID2=$!

echo "Waiting for servers to start..."
sleep 2

echo "=== Scheduler (3 iterations) ==="
$BRIDGE_PY "$SCRIPT_DIR/scripts/run_scheduler.py" \
    --config "$SCRIPT_DIR/configs/scheduler/openpi_sm2sm_sync.yaml" \
    --policy-url ws://localhost:$PORT_POLICY \
    --robot-url ws://localhost:$PORT_ROBOT \
    --overrides params.debug_iterations=3

echo "=== Done ==="
