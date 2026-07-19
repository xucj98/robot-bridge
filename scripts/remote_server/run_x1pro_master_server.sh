#!/bin/bash
# run_x1pro_master_server.sh — Start the X1 Pro master arm server
#
# SSHes to RB_MASTER_SSH and runs the Python script.
# The target machine should have RB_* env vars configured in .profile.
#
# Env vars (on the target machine):
#   RB_ROBOT_PORT            — TCP listen port（master 也是 robot，
#                              每台机器一份 RB_ROBOT_PORT；master 机器
#                              应为 9948，由 deployment/x1pro_master.sh
#                              写入 — 别在 master 机上跑 x1pro.sh）
#   RB_MASTER_PY             — python executable (default: python)
#   RB_X1PRO_MASTER_SDK_URL  — SDK URL (injected into params.sdk_url)
#
# Env vars (locally, for SSH):
#   RB_MASTER_SSH  — SSH target (required, e.g. xr@192.168.31.118)
#
# Usage:
#   bash run_x1pro_master_server.sh

set -uo pipefail

: "${RB_MASTER_SSH:?RB_MASTER_SSH is required (e.g. xr@192.168.31.118)}"

# Runs inside a remote tmux session (rb_master): ssh disconnects no
# longer kill the server; rerunning this script reattaches.
exec ssh -t "$RB_MASTER_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && exec bash scripts/remote_server/_tmux_run.sh rb_master \${RB_MASTER_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python} scripts/run_robot_server.py --config configs/robot_controllers/x1pro_master.yaml'"
