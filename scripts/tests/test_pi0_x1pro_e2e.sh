#!/bin/bash
# test_pi0_x1pro_e2e.sh — Pi0 policy + X1 Pro 真机端到端测试
#
# 启动 3 个组件:
#   1. Pi0 Policy Server (openpi venv, 需要 GPU)
#   2. X1 Pro Robot Server (sdk_robot venv, 运行在机器人上)
#   3. Scheduler (robot-bridge venv)
#
# 用法:
#   POLICY_CONFIG=pick_sm2sm \
#   POLICY_DIR=/path/to/checkpoint/ \
#   bash scripts/tests/test_pi0_x1pro_e2e.sh
#
# 必填环境变量:
#   POLICY_CONFIG — openpi config 名 (e.g. pick_sm2sm)
#   POLICY_DIR    — checkpoint 目录路径
#
# 可选环境变量:
#   OPENPI_PY       — openpi venv 的 python (默认: ~/Projects/openpi/.venv/bin/python)
#   X2ROBOT_SDK_PY  — x2robot sdk venv 的 python (默认: python3)
#   BRIDGE_PY       — robot-bridge venv 的 python (默认: python3)
#   ROBOT_HOST      — 机器人地址 (默认: 192.168.31.174)
#   ROBOT_SDK_URL   — x2robot SDK 连接地址 (默认: x2://192.168.31.174:50051)
#   PORT_POLICY     — policy server 端口 (默认: 8000)
#   PORT_ROBOT      — robot server 端口 (默认: 9000)
#   ITERATIONS      — 调度器循环次数 (默认: 0 = 无限)

set -uo pipefail

if [ -z "${POLICY_CONFIG:-}" ] || [ -z "${POLICY_DIR:-}" ]; then
    echo "Error: POLICY_CONFIG and POLICY_DIR are required"
    echo "Usage: POLICY_CONFIG=pick_sm2sm POLICY_DIR=/path/to/checkpoint bash $0"
    exit 1
fi

OPENPI_PY=${OPENPI_PY:-$HOME/Projects/openpi/.venv/bin/python}
X2ROBOT_SDK_PY=${X2ROBOT_SDK_PY:-python3}
BRIDGE_PY=${BRIDGE_PY:-python3}
ROBOT_HOST=${ROBOT_HOST:-192.168.31.174}
ROBOT_SDK_URL=${ROBOT_SDK_URL:-x2://$ROBOT_HOST:50051}
PORT_POLICY=${PORT_POLICY:-8000}
PORT_ROBOT=${PORT_ROBOT:-9000}
ITERATIONS=${ITERATIONS:-0}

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

echo "=== X1 Pro Robot Server (sdk_url=$ROBOT_SDK_URL) ==="
$X2ROBOT_SDK_PY "$SCRIPT_DIR/scripts/run_robot_server.py" \
    --config "$SCRIPT_DIR/configs/robot_controllers/x1pro.yaml" \
    --port $PORT_ROBOT \
    --overrides \
        params.sdk_url=$ROBOT_SDK_URL &

echo "Waiting for servers to start (model loading may take 10-30s)..."
for i in $(seq 1 60); do
    if $BRIDGE_PY -c "
from robot_bridge.transport.websocket import WebSocketClient
c = WebSocketClient(url='ws://localhost:$PORT_POLICY', timeout=2)
c.close()
" 2>/dev/null; then
        echo "Policy server ready after ${i}s"
        break
    fi
    sleep 1
done

echo "=== Scheduler ($([ $ITERATIONS -gt 0 ] && echo \"$ITERATIONS iterations\" || echo \"unlimited\")) ==="
$BRIDGE_PY "$SCRIPT_DIR/scripts/run_scheduler.py" \
    --config "$SCRIPT_DIR/configs/scheduler/openpi_sm2sm_sync.yaml" \
    --policy-url ws://localhost:$PORT_POLICY \
    --robot-url ws://localhost:$PORT_ROBOT \
    --overrides \
        params.debug_iterations=$ITERATIONS

echo "=== Done ==="
