#!/bin/bash
# run_policy_server.sh — Start the policy server
#
# Runs locally or remotely (via SSH) depending on RB_POLICY_HOST.
# Can be used standalone or called from test_pi0_x1pro_takeover_e2e.sh.
#
# Usage (standalone):
#   RB_POLICY_CONFIG=pick_sm2sm \
#   RB_POLICY_DIR=/path/to/checkpoint \
#   bash scripts/server/run_policy_server.sh
#
# Environment variables:
#   RB_POLICY_CONFIG  — openpi config name (required)
#   RB_POLICY_DIR     — checkpoint directory path (required)
#   RB_POLICY_HOST    — target machine (default: 127.0.0.1)
#   RB_POLICY_USER    — SSH user (needed if HOST != 127.0.0.1)
#   RB_POLICY_PORT    — listen port (default: 8946)
#   RB_POLICY_PY      — venv python (default: $HOME/Projects/openpi/.venv/bin/python)
#   RB_POLICY_REPO    — code directory (default: $HOME/Projects/robot-bridge)

set -uo pipefail

if [ -z "${RB_POLICY_CONFIG:-}" ] || [ -z "${RB_POLICY_DIR:-}" ]; then
    echo "Error: RB_POLICY_CONFIG and RB_POLICY_DIR are required"
    exit 1
fi

RB_POLICY_HOST=${RB_POLICY_HOST:-127.0.0.1}
RB_POLICY_USER=${RB_POLICY_USER:-}
RB_POLICY_PORT=${RB_POLICY_PORT:-8946}
RB_POLICY_PY=${RB_POLICY_PY:-\$HOME/Projects/openpi/.venv/bin/python}
RB_POLICY_REPO=${RB_POLICY_REPO:-\$HOME/Projects/robot-bridge}

CMD="fuser -k ${RB_POLICY_PORT}/tcp 2>/dev/null; sleep 1; \
cd $RB_POLICY_REPO && $RB_POLICY_PY scripts/run_policy_server.py \
    --config configs/policy_backends/openpi.yaml \
    --port $RB_POLICY_PORT \
    --overrides \
        params.policy_config=$RB_POLICY_CONFIG \
        params.policy_dir=$RB_POLICY_DIR"

if [ "$RB_POLICY_HOST" = "127.0.0.1" ] || [ "$RB_POLICY_HOST" = "localhost" ]; then
    exec bash -c "$CMD"
else
    exec ssh -t "${RB_POLICY_USER:+$RB_POLICY_USER@}$RB_POLICY_HOST" "$CMD"
fi
