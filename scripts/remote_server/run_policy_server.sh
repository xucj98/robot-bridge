#!/bin/bash
# run_policy_server.sh — Start the policy server on remote
#
# SSHes to RB_POLICY_SSH and runs the Python script.
# The target machine should have RB_* env vars configured in .profile.
#
# Env vars (on the target machine):
#   RB_POLICY_PORT             — listen port (default: 8000)
#   RB_POLICY_GPU              — CUDA_VISIBLE_DEVICES value (default: 0)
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

# Runs inside a remote tmux session (rb_policy): ssh disconnects no
# longer kill the server; rerunning this script reattaches.
# GPU is selected via RB_POLICY_GPU on the target machine (default 0).
exec ssh -t "$RB_POLICY_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && exec bash scripts/remote_server/_tmux_run.sh rb_policy env CUDA_VISIBLE_DEVICES=\${RB_POLICY_GPU:-0} \${RB_POLICY_PY:-\$HOME/Projects/openpi/.venv/bin/python} scripts/run_policy_server.py --config $CONFIG'"
