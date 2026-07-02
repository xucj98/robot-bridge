#!/bin/bash
# run_scheduler.sh — Start the takeover scheduler
#
# Runs locally or remotely (via SSH) depending on RB_SCHEDULER_HOST.
# The scheduler connects to policy, slave, and master servers via WebSocket,
# and relays teleop data via UDP.
#
# Usage (standalone):
#   RB_POLICY_HOST=192.168.31.51 \
#   RB_ROBOT_HOST=192.168.31.174 \
#   RB_MASTER_HOST=192.168.31.118 \
#   RB_SCHEDULER_HOST=192.168.31.118 \
#   bash scripts/server/run_scheduler.sh
#
# Environment variables:
#   RB_SCHEDULER_HOST     — target machine (default: 127.0.0.1)
#   RB_SCHEDULER_USER     — SSH user (needed if HOST != 127.0.0.1)
#   RB_SCHEDULER_UDP_PORT — UDP listen port for master state push (default: 9950)
#   RB_SCHEDULER_CONFIG   — scheduler config name (default: openpi_sm2sm_async_takeover)
#   RB_SCHEDULER_REPO     — code directory (default: $HOME/Projects/robot-bridge)
#   RB_BRIDGE_PY          — venv python (default: $HOME/Projects/robot-bridge/.venv/bin/python)
#
#   RB_POLICY_HOST / RB_POLICY_PORT — used to construct policy-url
#   RB_ROBOT_HOST  / RB_ROBOT_PORT  — used to construct robot-url
#   RB_MASTER_HOST / RB_MASTER_PORT — used to construct master-url
#   RB_ROBOT_UDP_PORT               — slave UDP port (forwarded to, default: 9947)
#
# Note: If scheduler runs on a remote machine, all *_HOST variables must be
#       set to IPs reachable from that machine (not 127.0.0.1).

set -uo pipefail

RB_SCHEDULER_HOST=${RB_SCHEDULER_HOST:-127.0.0.1}
RB_SCHEDULER_USER=${RB_SCHEDULER_USER:-}
RB_SCHEDULER_UDP_PORT=${RB_SCHEDULER_UDP_PORT:-9950}
RB_SCHEDULER_CONFIG=${RB_SCHEDULER_CONFIG:-openpi_sm2sm_async_takeover}
RB_SCHEDULER_REPO=${RB_SCHEDULER_REPO:-\$HOME/Projects/robot-bridge}
RB_BRIDGE_PY=${RB_BRIDGE_PY:-\$HOME/Projects/robot-bridge/.venv/bin/python}

RB_POLICY_HOST=${RB_POLICY_HOST:-127.0.0.1}
RB_POLICY_PORT=${RB_POLICY_PORT:-8946}
RB_ROBOT_HOST=${RB_ROBOT_HOST:-127.0.0.1}
RB_ROBOT_PORT=${RB_ROBOT_PORT:-9946}
RB_MASTER_HOST=${RB_MASTER_HOST:-127.0.0.1}
RB_MASTER_PORT=${RB_MASTER_PORT:-9948}
RB_ROBOT_UDP_PORT=${RB_ROBOT_UDP_PORT:-9947}

POLICY_URL="ws://$RB_POLICY_HOST:$RB_POLICY_PORT"
ROBOT_URL="ws://$RB_ROBOT_HOST:$RB_ROBOT_PORT"
MASTER_URL="ws://$RB_MASTER_HOST:$RB_MASTER_PORT"

CMD="fuser -k ${RB_SCHEDULER_UDP_PORT}/udp 2>/dev/null; sleep 1; \
cd $RB_SCHEDULER_REPO && $RB_BRIDGE_PY scripts/run_scheduler.py \
    --config configs/scheduler/${RB_SCHEDULER_CONFIG}.yaml \
    --policy-url $POLICY_URL \
    --robot-url $ROBOT_URL \
    --master-url $MASTER_URL \
    --overrides \
        params.slave_udp_port=$RB_ROBOT_UDP_PORT \
        params.master_udp_port=$RB_SCHEDULER_UDP_PORT \
        params.debug_iterations=0"

if [ "$RB_SCHEDULER_HOST" = "127.0.0.1" ] || [ "$RB_SCHEDULER_HOST" = "localhost" ]; then
    exec bash -c "$CMD"
else
    exec ssh -t "${RB_SCHEDULER_USER:+$RB_SCHEDULER_USER@}$RB_SCHEDULER_HOST" "$CMD"
fi
