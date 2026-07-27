#!/bin/bash
# run_policy_manager.sh — Start the policy manager on the policy machine
#
# SSHes to RB_POLICY_SSH and runs the manager inside a tmux session
# (rb_policy_manager).  The manager owns the policy server as a child
# process — do not also start run_policy_server.sh on the same machine
# (it skips itself if the policy port is already served).
#
# Env vars (on the target machine):
#   RB_POLICY_MANAGER_PORT   — web UI / API port (default: 8100)
#   RB_POLICY_PORT           — policy server port for spawned children
#   RB_POLICY_GPU            — CUDA_VISIBLE_DEVICES for children (default: 0)
#   RB_PY                    — python 解释器（默认 openpi venv）
#   RB_OPENPI_CKPT_ROOT      — 本地模型库根目录（默认取 yaml）
#   RB_OPENPI_TRAIN_URLS     — 训练服务器列表（默认取 yaml）
#
# Env vars (locally, for SSH):
#   RB_POLICY_SSH  — SSH target (required, e.g. xr@192.168.31.51)
#
# Usage:
#   bash run_policy_manager.sh [configs/policy_manager.yaml]

set -uo pipefail

: "${RB_POLICY_SSH:?RB_POLICY_SSH is required (e.g. xr@192.168.31.51)}"

CONFIG=${1:-configs/policy_manager.yaml}

exec ssh -t "$RB_POLICY_SSH" \
    "bash -lc 'cd \${RB_REPO:-\$HOME/Projects/robot-bridge} && exec bash scripts/remote_server/_tmux_run.sh rb_policy_manager \${RB_PY:-\$HOME/Projects/openpi/.venv/bin/python} scripts/run_policy_manager.py --config $CONFIG'"
