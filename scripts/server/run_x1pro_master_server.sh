#!/bin/bash
# run_x1pro_master_server.sh — Start the X1 Pro master arm server
#
# Runs locally or remotely (via SSH) depending on RB_MASTER_HOST.
# Can be used standalone or called from test_pi0_x1pro_takeover_e2e.sh.
#
# Usage (standalone):
#   RB_MASTER_HOST=192.168.31.118 \
#   bash scripts/server/run_x1pro_master_server.sh
#
# Environment variables:
#   RB_MASTER_HOST     — target machine (default: 127.0.0.1)
#   RB_MASTER_USER     — SSH user (default: xr, used if HOST != 127.0.0.1)
#   RB_MASTER_PORT     — TCP listen port (default: 9948)
#   RB_MASTER_PY       — venv python (default: $HOME/Projects/sdk_robot/.venv/bin/python3)
#   RB_MASTER_REPO     — code directory (default: $HOME/Projects/robot-bridge)
#   RB_MASTER_SDK_URL  — SDK URL (default: x2://127.0.0.1:50051)

set -uo pipefail

RB_MASTER_HOST=${RB_MASTER_HOST:-127.0.0.1}
RB_MASTER_USER=${RB_MASTER_USER:-xr}
RB_MASTER_PORT=${RB_MASTER_PORT:-9948}
RB_MASTER_PY=${RB_MASTER_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python3}
RB_MASTER_REPO=${RB_MASTER_REPO:-\$HOME/Projects/robot-bridge}
RB_MASTER_SDK_URL=${RB_MASTER_SDK_URL:-x2://127.0.0.1:50051}

CMD="fuser -k ${RB_MASTER_PORT}/tcp 2>/dev/null; sleep 1; \
cd $RB_MASTER_REPO && $RB_MASTER_PY scripts/run_robot_server.py \
    --config configs/robot_controllers/x1pro_master.yaml \
    --port $RB_MASTER_PORT \
    --overrides \
        params.sdk_url=$RB_MASTER_SDK_URL"

if [ "$RB_MASTER_HOST" = "127.0.0.1" ] || [ "$RB_MASTER_HOST" = "localhost" ]; then
    exec bash -c "$CMD"
else
    exec ssh -t "${RB_MASTER_USER:+$RB_MASTER_USER@}$RB_MASTER_HOST" "$CMD"
fi
