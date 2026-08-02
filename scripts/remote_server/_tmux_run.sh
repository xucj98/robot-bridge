#!/bin/bash
# _tmux_run.sh — run a command inside a tmux session on this machine.
#
# Used by the run_*_server.sh wrappers (executed on the TARGET machine).
# Behaviour:
#   - session exists      → attach to it (the server keeps running
#                           across ssh disconnects; Ctrl-B d detaches)
#   - session missing     → create it and run the command
#   - command exits/crashes → pane stays open until Enter, so the
#                           error output survives for inspection
#
# The command runs under `bash -lc` inside the pane, so ~/.profile env
# (RB_* vars) is freshly loaded on every start — even when the tmux
# server itself was started long ago with stale environment.
#
# RB_TMUX_DETACHED=1 switches both branches to non-interactive, for
# callers that must get their exit code back instead of being parked in
# an attached pane (the launcher, which is a daemon):
#   - session exists  → report and exit 0 (no attach)
#   - session missing → create it detached and exit 0
# Unset (the default), behaviour is exactly as described above.
#
# Usage: _tmux_run.sh <session-name> <command> [args...]

set -uo pipefail

SESSION=$1
shift

if tmux has-session -t "$SESSION" 2>/dev/null; then
    if [ -n "${RB_TMUX_DETACHED:-}" ]; then
        echo "[tmux] session '$SESSION' already running"
        exit 0
    fi
    echo "[tmux] attaching to running session '$SESSION' (Ctrl-B d = detach, Ctrl-C = stop server)"
    exec tmux attach -t "$SESSION"
fi

printf -v CMD '%q ' "$@"
# The pane stays open after the command exits, so the error output of a
# failed start survives for inspection (the launcher reads it back with
# `tmux capture-pane`).
PANE_CMD="bash -lc 'cd $PWD && $CMD'; echo; echo '[process exited — press Enter to close the session]'; read"

if [ -n "${RB_TMUX_DETACHED:-}" ]; then
    tmux new-session -d -s "$SESSION" "$PANE_CMD"
    echo "[tmux] session '$SESSION' started (detached)"
    exit 0
fi

exec tmux new-session -s "$SESSION" "$PANE_CMD"
