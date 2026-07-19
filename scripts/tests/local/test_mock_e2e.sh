#!/bin/bash
# test_mock_e2e.sh — 全 mock 链路测试
#
# 不需要真实机器人或 GPU，任何装了 robot-bridge 的环境可跑。
#
# 用法:
#   bash scripts/tests/test_mock_e2e.sh

set -uo pipefail

cd "$(dirname "$0")/../../.."

cleanup() { kill %1 %2 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT

echo "=== Mock Policy Server ==="
${RB_PY:-.venv/bin/python} scripts/run_policy_server.py \
    --config configs/policy_backends/mock.yaml \
    --port 8000 &

echo "=== Mock Robot Server ==="
${RB_PY:-.venv/bin/python} scripts/run_robot_server.py \
    --config configs/robot_controllers/mock.yaml \
    --port 9000 &

echo "Waiting for servers to start..."
sleep 2

echo "=== Scheduler (3 iterations) ==="
${RB_PY:-.venv/bin/python} scripts/run_scheduler.py \
    --config configs/scheduler/openpi_sm2sm_sync.yaml \
    --policy-url ws://127.0.0.1:8000 \
    --robot-url ws://127.0.0.1:9000 \
    --overrides \
        params.debug_iterations=5


echo "=== Done ==="
