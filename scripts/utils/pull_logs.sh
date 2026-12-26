#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash scripts/utils/pull_logs.sh [--dry-run|-n] <ssh-host>"
  echo "Example: bash scripts/utils/pull_logs.sh policy.example.org"
  echo "Example: bash scripts/utils/pull_logs.sh --dry-run policy.example.org"
}

dry_run=0
if [[ $# -eq 2 && ( "$1" == "--dry-run" || "$1" == "-n" ) ]]; then
  dry_run=1
  shift
fi

if [[ $# -ne 1 ]]; then
  usage
  exit 2
fi

host="$1"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "${RB_REPO:-${script_dir}/../..}" && pwd)"
safe_host="$(printf '%s' "${host}" | tr -c 'A-Za-z0-9_.@-' '_')"
remote_repo="$(ssh "${host}" 'printf "%s" "${RB_REPO:-$HOME/Projects/robot-bridge}"')"
source="${host}:${remote_repo}/logs/"
target="${repo_dir}/logs/${safe_host}/"

rsync_opts=(-az)
if [[ "${dry_run}" -eq 1 ]]; then
  rsync_opts+=(-n --itemize-changes)
else
  rsync_opts+=(--itemize-changes --info=progress2)
  mkdir -p "${target}"
fi

rsync "${rsync_opts[@]}" "${source}" "${target}"
