#!/bin/bash
# run_x1pro_server.sh — Start the X1 Pro slave robot server
#
# Runs locally or remotely (via SSH) depending on RB_ROBOT_HOST.
# Can be used standalone or called from test_pi0_x1pro_takeover_e2e.sh.
#
# Usage (standalone):
#   RB_ROBOT_HOST=192.168.31.174 \
#   bash scripts/server/run_x1pro_server.sh
#
# Environment variables:
#   RB_ROBOT_HOST      — target machine (default: 127.0.0.1)
#   RB_ROBOT_USER      — SSH user (default: xr, used if HOST != 127.0.0.1)
#   RB_ROBOT_PORT      — TCP listen port (default: 9946)
#   RB_ROBOT_UDP_PORT  — UDP listen port for teleop (default: 9947)
#   RB_ROBOT_PY        — venv python (default: $HOME/Projects/sdk_robot/.venv/bin/python3)
#   RB_ROBOT_REPO      — code directory (default: $HOME/Projects/robot-bridge)
#   RB_X2ROBOT_SDK_URL — SDK URL (default: x2://127.0.0.1:50051)

set -uo pipefail

RB_ROBOT_HOST=${RB_ROBOT_HOST:-127.0.0.1}
RB_ROBOT_USER=${RB_ROBOT_USER:-xr}
RB_ROBOT_PORT=${RB_ROBOT_PORT:-9946}
RB_ROBOT_UDP_PORT=${RB_ROBOT_UDP_PORT:-9947}
RB_ROBOT_PY=${RB_ROBOT_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python3}
RB_ROBOT_REPO=${RB_ROBOT_REPO:-\$HOME/Projects/robot-bridge}
RB_X2ROBOT_SDK_URL=${RB_X2ROBOT_SDK_URL:-x2://127.0.0.1:50051}

CMD="fuser -k ${RB_ROBOT_PORT}/tcp 2>/dev/null; fuser -k ${RB_ROBOT_UDP_PORT}/udp 2>/dev/null; sleep 1; \
cd $RB_ROBOT_REPO && $RB_ROBOT_PY scripts/run_robot_server.py \
    --config configs/robot_controllers/x1pro.yaml \
    --port $RB_ROBOT_PORT \
    --udp-port $RB_ROBOT_UDP_PORT \
    --overrides \
        params.sdk_url=$RB_X2ROBOT_SDK_URL"

if [ "$RB_ROBOT_HOST" = "127.0.0.1" ] || [ "$RB_ROBOT_HOST" = "localhost" ]; then
    exec bash -c "$CMD"
else
    exec ssh -t "${RB_ROBOT_USER:+$RB_ROBOT_USER@}$RB_ROBOT_HOST" "$CMD"
fi
