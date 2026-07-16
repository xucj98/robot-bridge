#!/bin/bash
# run_scheduler.sh — Start the scheduler
#
# SSHes to RB_SCHEDULER_SSH and runs the Python script.
# The target machine should have RB_* env vars configured in .profile.
#
# Env vars (on the target machine):
#   RB_SCHEDULER_PY    — python executable (default: ~/Projects/robot-bridge/.venv/bin/python)
#
# Env vars (on the local machine):
#   RB_POLICY_URL      — policy server WebSocket URL
#   RB_ROBOT_URL       — robot server WebSocket URL
#   RB_MASTER_URL      — master server WebSocket URL
#
#   UDP ports are derived: slave_udp = robot_url port + 1, master_udp = master_url port + 1
#
# Env vars (locally, for SSH):
#   RB_SCHEDULER_SSH  — SSH target (required, e.g. xr@192.168.31.118)
#
# Usage:
#   bash run_scheduler.sh [config_path]

set -uo pipefail

: "${RB_SCHEDULER_SSH:?RB_SCHEDULER_SSH is required (e.g. xr@192.168.31.118)}"

CONFIG=${1:-configs/scheduler/openpi_sm2sm_async_takeover.yaml}

# Runs inside a remote tmux session (rb_scheduler): ssh disconnects no
# longer kill the scheduler; rerunning this script reattaches.  The
# keyboard shortcuts work inside the tmux pane as before.
# The control web UI is enabled here (interactive deployment entry
# point); port from the target machine's RB_CONTROL_PORT, default 8088.
exec ssh -t "$RB_SCHEDULER_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && exec bash scripts/remote_server/_tmux_run.sh rb_scheduler \${RB_SCHEDULER_PY:-\$HOME/Projects/robot-bridge/.venv/bin/python} scripts/run_scheduler.py --config $CONFIG --policy-url $RB_POLICY_URL --robot-url $RB_ROBOT_URL --master-url $RB_MASTER_URL --control-port \${RB_CONTROL_PORT:-8088}'"
