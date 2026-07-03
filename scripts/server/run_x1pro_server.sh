#!/bin/bash
# run_x1pro_server.sh — Start the X1 Pro slave robot server
#
# SSHes to RB_ROBOT_SSH and runs the Python script.
# The target machine should have RB_* env vars configured in .profile.
#
# Env vars (on the target machine):
#   RB_ROBOT_PORT       — TCP listen port (default: 9000, UDP = TCP + 1)
#   RB_ROBOT_PY         — python executable (default: python)
#   RB_X1PRO_SDK_URL    — SDK URL (injected into params.sdk_url)
#
# Env vars (locally, for SSH):
#   RB_ROBOT_SSH  — SSH target (required, e.g. xr@192.168.31.174)
#
# Usage:
#   bash run_x1pro_server.sh

set -uo pipefail

: "${RB_ROBOT_SSH:?RB_ROBOT_SSH is required (e.g. xr@192.168.31.174)}"

exec ssh -t "$RB_ROBOT_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && \${RB_ROBOT_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python} scripts/run_robot_server.py --config configs/robot_controllers/x1pro.yaml'"
