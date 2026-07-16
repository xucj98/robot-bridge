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
# Usage: _tmux_run.sh <session-name> <command> [args...]

set -uo pipefail

SESSION=$1
shift

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[tmux] attaching to running session '$SESSION' (Ctrl-B d = detach, Ctrl-C = stop server)"
    exec tmux attach -t "$SESSION"
fi

printf -v CMD '%q ' "$@"
exec tmux new-session -s "$SESSION" \
    "bash -lc 'cd $PWD && $CMD'; echo; echo '[process exited — press Enter to close the session]'; read"
