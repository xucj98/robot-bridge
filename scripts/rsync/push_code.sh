#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash scripts/rsync/push_code.sh [--dry-run|-n] <ssh-host>"
  echo "Example: bash scripts/rsync/push_code.sh jx-4090-2"
  echo "Example: bash scripts/rsync/push_code.sh --dry-run jx-4090-2"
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
remote_repo="$(ssh "${host}" 'printf "%s" "${RB_REPO:-$HOME/Projects/robot-bridge}"')"
target="${host}:${remote_repo}/"

rsync_opts=(-az)
if [[ "${dry_run}" -eq 1 ]]; then
  rsync_opts+=(-n --itemize-changes)
else
  rsync_opts+=(--itemize-changes --info=progress2)
fi

excludes=(
  --exclude='.git/'
  --exclude='.venv/'
  --exclude='venv/'
  --exclude='env/'
  --exclude='__pycache__/'
  --exclude='*.py[cod]'
  --exclude='*.egg-info/'
  --exclude='.pytest_cache/'
  --exclude='.coverage'
  --exclude='htmlcov/'
  --exclude='.mypy_cache/'
  --exclude='.ruff_cache/'
  --exclude='.vscode/'
  --exclude='.idea/'
  --exclude='*.swp'
  --exclude='*.swo'
  --exclude='*~'
  --exclude='.DS_Store'
  --exclude='Thumbs.db'
  --exclude='*.log'
  --exclude='logs/'
  --exclude='tmp/'
  --exclude='outputs/'
  --exclude='data/'
  --exclude='datasets/'
  --exclude='*.mcap'
  --exclude='*.mp4'
)

rsync "${rsync_opts[@]}" "${excludes[@]}" "${repo_dir}/" "${target}"
