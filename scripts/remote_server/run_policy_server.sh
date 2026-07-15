#!/bin/bash
# run_policy_server.sh — Start the policy server on remote
#
# SSHes to RB_POLICY_SSH and runs the Python script.
# The target machine should have RB_* env vars configured in .profile.
#
# Env vars (on the target machine):
#   RB_POLICY_PORT             — listen port (default: 8000)
#   RB_POLICY_PY               — python executable (default: \$HOME/Projects/openpi/.venv/bin/python)
#   RB_OPENPI_POLICY_DIR       — checkpoint directory
#   RB_OPENPI_POLICY_CONFIG    — openpi config name（仅老 checkpoint 需要）
#
# Env vars (locally, for SSH):
#   RB_POLICY_SSH  — SSH target (required, e.g. xr@192.168.31.51)
#
# Usage:
#   bash run_policy_server.sh configs/policy_backends/openpi.yaml

set -uo pipefail

: "${RB_POLICY_SSH:?RB_POLICY_SSH is required (e.g. xr@192.168.31.51)}"

CONFIG=${1:-configs/policy_backends/openpi.yaml}

exec ssh -t "$RB_POLICY_SSH" \
    "CUDA_VISIBLE_DEVICES=0 bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && \${RB_POLICY_PY:-\$HOME/Projects/openpi/.venv/bin/python} scripts/run_policy_server.py --config $CONFIG'"
