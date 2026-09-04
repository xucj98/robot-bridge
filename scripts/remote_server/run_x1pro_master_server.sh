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
#   RB_PY                    — python 解释器（默认 sdk_robot venv）
#   RB_X1PRO_MASTER_SDK_URL  — SDK URL (injected into params.sdk_url)
#
# Env vars (locally, for SSH):
#   RB_MASTER_SSH  — SSH target (required, e.g. xr@192.168.31.118)
#   RB_SSH_OPTS    — extra ssh options, space separated (the launcher
#                    passes -i/IdentitiesOnly so its own key is used)
#   RB_TMUX_DETACHED — see _tmux_run.sh (launcher uses it; unset = as before)
#
# Usage:
#   bash run_x1pro_master_server.sh

set -uo pipefail

: "${RB_MASTER_SSH:?RB_MASTER_SSH is required (e.g. xr@192.168.31.118)}"

# Only ask for a tty when we have one: the launcher is a daemon, and the
# tmux session brings its own pty.
tty_opt=(-T)
[ -t 0 ] && tty_opt=(-t)

# Runs inside a remote tmux session (rb_master): ssh disconnects no
# longer kill the server; rerunning this script reattaches.
# RB_TMUX_DETACHED has to be spelled into the remote command — ssh does
# not forward environment variables.
# shellcheck disable=SC2086  # RB_SSH_OPTS is a list of options on purpose
exec ssh "${tty_opt[@]}" ${RB_SSH_OPTS:-} "$RB_MASTER_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && export RB_TMUX_DETACHED=${RB_TMUX_DETACHED:-}; exec bash scripts/remote_server/_tmux_run.sh rb_master \${RB_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python} scripts/run_robot_server.py --config configs/robot_controllers/x1pro_master.yaml'"
