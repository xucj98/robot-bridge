#!/bin/bash
# test_move_right_arm.sh — 右臂 z 轴往复运动测试 (真实机器人)
#
# 启动 3 个组件:
#   1. Move Policy Server (base python, 不需要 GPU)
#   2. X1 Pro Server (x2robot sdk venv)
#   3. Scheduler (openpi_sm2sm_sync, robot-bridge venv)
#
# 用法:
#   bash scripts/tests/test_move_right_arm.sh
#
# 可选环境变量:
#   OPENPI_PY       — openpi venv 的 python (默认: ~/Projects/openpi/.venv/bin/python)
#   X2ROBOT_SDK_PY  — x2robot sdk venv 的 python (默认: ~/Projects/sdk_robot/.venv/bin/python3)
#   BRIDGE_PY       — robot-bridge venv 的 python (默认: python3)
#   PORT_POLICY     — policy server 端口 (默认: 8000)
#   PORT_ROBOT      — robot server 端口 (默认: 9000)
#   ITERATIONS      — 调度器循环次数 (默认: 10)

set -uo pipefail

BRIDGE_PY=${BRIDGE_PY:-python3}
OPENPI_PY=${OPENPI_PY:-$HOME/Projects/openpi/.venv/bin/python}
X2ROBOT_SDK_PY=${X2ROBOT_SDK_PY:-$HOME/Projects/sdk_robot/.venv/bin/python3}
PORT_POLICY=${PORT_POLICY:-8000}
PORT_ROBOT=${PORT_ROBOT:-9000}
ITERATIONS=${ITERATIONS:-10}

SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

cleanup() {
    kill %1 %2 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== Move Policy Server ==="
$OPENPI_PY "$SCRIPT_DIR/scripts/run_policy_server.py" \
    --config "$SCRIPT_DIR/configs/policy_backends/move.yaml" \
    --port $PORT_POLICY &
PID1=$!

echo "=== X1 Pro Server ==="
$X2ROBOT_SDK_PY "$SCRIPT_DIR/scripts/run_robot_server.py" \
    --config "$SCRIPT_DIR/configs/robot_controllers/x1pro.yaml" \
    --port $PORT_ROBOT &
PID2=$!

echo "Waiting for servers to start..."
sleep 3

echo "=== Scheduler ($ITERATIONS iterations) ==="
$BRIDGE_PY "$SCRIPT_DIR/scripts/run_scheduler.py" \
    --config "$SCRIPT_DIR/configs/scheduler/openpi_sm2sm_sync.yaml" \
    --policy-url ws://localhost:$PORT_POLICY \
    --robot-url ws://localhost:$PORT_ROBOT \
    --overrides params.debug_iterations=$ITERATIONS

echo "=== Done ==="
