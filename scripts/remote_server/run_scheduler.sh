#!/bin/bash
# run_scheduler.sh — Start the scheduler
#
# SSHes to RB_SCHEDULER_SSH and runs the Python script.
# The target machine should have RB_* env vars configured in .profile.
#
# Env vars (on the target machine):
#   RB_PY              — python 解释器（默认 sdk_robot venv）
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
#   RB_SSH_OPTS       — extra ssh options, space separated (the launcher
#                       passes -i/IdentitiesOnly so its own key is used)
#   RB_TMUX_DETACHED  — see _tmux_run.sh (launcher uses it; unset = as before)
#
# Usage:
#   bash run_scheduler.sh [config_path]

set -uo pipefail

: "${RB_SCHEDULER_SSH:?RB_SCHEDULER_SSH is required (e.g. xr@192.168.31.118)}"

CONFIG=${1:-configs/scheduler/openpi_takeover.yaml}

# Runs inside a remote tmux session (rb_scheduler): ssh disconnects no
# longer kill the scheduler; rerunning this script reattaches.  The
# keyboard shortcuts work inside the tmux pane as before.
# The control web UI is enabled here (interactive deployment entry
# point); port from the target machine's RB_CONTROL_PORT, default 8088.
# Only ask for a tty when we have one: the launcher is a daemon, and the
# tmux session brings its own pty.
tty_opt=(-T)
[ -t 0 ] && tty_opt=(-t)

# RB_TMUX_DETACHED has to be spelled into the remote command — ssh does
# not forward environment variables.
# shellcheck disable=SC2086  # RB_SSH_OPTS is a list of options on purpose
exec ssh "${tty_opt[@]}" ${RB_SSH_OPTS:-} "$RB_SCHEDULER_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && export RB_TMUX_DETACHED=${RB_TMUX_DETACHED:-}; exec bash scripts/remote_server/_tmux_run.sh rb_scheduler \${RB_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python} scripts/run_scheduler.py --config $CONFIG --policy-url $RB_POLICY_URL --robot-url $RB_ROBOT_URL --master-url $RB_MASTER_URL --control-port \${RB_CONTROL_PORT:-8088}'"
