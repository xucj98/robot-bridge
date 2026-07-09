#!/bin/bash
# test_pi0_mock_e2e.sh — Pi0 policy + mock robot 测试
#
# 需要真实 Pi0 模型和 GPU，但不需要真实机器人。
#
# 用法:
#   RB_POLICY_PY=/path/to/python/for/policy \
#   RB_OPENPI_POLICY_CONFIG=config-name \
#   RB_OPENPI_POLICY_DIR=/path/to/checkpoint \
#   bash scripts/tests/test_pi0_mock_e2e.sh

export RB_LOG_LEVEL=${RB_LOG_LEVEL:-DEBUG}

set -uo pipefail

if [ -z "${RB_OPENPI_POLICY_CONFIG:-}" ] || [ -z "${RB_OPENPI_POLICY_DIR:-}" ]; then
    echo "Error: RB_OPENPI_POLICY_CONFIG and RB_OPENPI_POLICY_DIR are required"
    exit 1
fi

RB_POLICY_PY=${RB_POLICY_PY:-$HOME/Projects/openpi/.venv/bin/python}

cd "$(dirname "$0")/../../.."

cleanup() { kill %1 %2 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT

echo "=== Pi0 Policy Server (config=$RB_OPENPI_POLICY_CONFIG) ==="
$RB_POLICY_PY scripts/run_policy_server.py \
    --config configs/policy_backends/openpi.yaml \
    --port 8000 &

echo "=== Mock Robot Server ==="
.venv/bin/python scripts/run_robot_server.py \
    --config configs/robot_controllers/mock.yaml \
    --port 9000 &

echo "=== Scheduler (10 iterations) ==="
.venv/bin/python scripts/run_scheduler.py \
    --config configs/scheduler/openpi_sm2sm_sync.yaml \
    --policy-url ws://localhost:8000 \
    --robot-url ws://localhost:9000 \
    --overrides \
        params.debug_iterations=10

echo "=== Done ==="
