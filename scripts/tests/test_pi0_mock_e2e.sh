#!/bin/bash
# test_pi0_mock_e2e.sh — Pi0 policy + mock robot 测试
#
# 需要真实 Pi0 模型和 GPU，但不需要真实机器人。
#
# 用法:
#   OPENPI_PY=/path/to/openpi/.venv/bin/python \
#   X2ROBOT_SDK_PY=/path/to/sdk_robot/.venv/bin/python3 \
#   POLICY_CONFIG=pick_sm2sm \
#   POLICY_DIR=/path/to/checkpoints/pick_0620_sm2sm_h3f2oro_a30_dm10dh50df50po20 \
#   bash scripts/tests/test_pi0_mock_e2e.sh
#
# 必填环境变量:
#   POLICY_CONFIG — openpi config 名 (e.g. pick_sm2sm)
#   POLICY_DIR    — checkpoint 目录路径
#
# 可选环境变量:
#   OPENPI_PY       — openpi venv 的 python (默认: python3)
#   X2ROBOT_SDK_PY  — x2robot sdk venv 的 python (默认: python3)
#   PORT_POLICY     — policy server 端口 (默认: 8000)
#   PORT_ROBOT      — robot server 端口 (默认: 9000)

set -uo pipefail

if [ -z "${POLICY_CONFIG:-}" ] || [ -z "${POLICY_DIR:-}" ]; then
    echo "Error: POLICY_CONFIG and POLICY_DIR are required"
    echo "Usage: POLICY_CONFIG=pick_sm2sm POLICY_DIR=/path/to/checkpoint bash $0"
    exit 1
fi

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

echo "=== Pi0 Policy Server (config=$POLICY_CONFIG, dir=$POLICY_DIR) ==="
$OPENPI_PY "$SCRIPT_DIR/scripts/run_policy_server.py" \
    --config "$SCRIPT_DIR/configs/policy_backends/openpi.yaml" \
    --port $PORT_POLICY \
    --overrides params.policy_config=$POLICY_CONFIG params.policy_dir=$POLICY_DIR &
PID1=$!

echo "=== Mock Robot Server ==="
$X2ROBOT_SDK_PY "$SCRIPT_DIR/scripts/run_robot_server.py" \
    --config "$SCRIPT_DIR/configs/robot_controllers/mock.yaml" \
    --port $PORT_ROBOT &
PID2=$!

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

echo "=== Scheduler (3 iterations) ==="
$OPENPI_PY "$SCRIPT_DIR/scripts/run_scheduler.py" \
    --config "$SCRIPT_DIR/configs/scheduler/openpi_sm2sm_sync.yaml" \
    --policy-url ws://localhost:$PORT_POLICY \
    --robot-url ws://localhost:$PORT_ROBOT \
    --overrides \
      params.policy_config=$POLICY_CONFIG \
      params.policy_dir=$POLICY_DIR \
      params.num_iterations=3

echo "=== Done ==="
