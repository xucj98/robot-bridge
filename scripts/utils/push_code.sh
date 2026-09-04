#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash scripts/utils/push_code.sh [--dry-run|-n] <ssh-host>|auto"
  echo "Example: bash scripts/utils/push_code.sh jx-4090-2"
  echo "Example: bash scripts/utils/push_code.sh --dry-run jx-4090-2"
  echo ""
  echo "auto: push to every host found in RB_POLICY_SSH / RB_MASTER_SSH /"
  echo "      RB_ROBOT_SSH / RB_SCHEDULER_SSH (deduplicated); unreachable"
  echo "      hosts are skipped with a warning."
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

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "${RB_REPO:-${script_dir}/../..}" && pwd)"

rsync_opts=(-az)
if [[ "${dry_run}" -eq 1 ]]; then
  rsync_opts+=(-n --itemize-changes)
else
  # macOS ships openrsync/rsync 2.6.9, which doesn't implement
  # ``--info=progress2``.  Keep the compact aggregate progress on newer
  # rsync and fall back to the portable per-file progress display.
  if rsync --help 2>&1 | grep -q -- '--info'; then
    rsync_opts+=(--itemize-changes --info=progress2)
  else
    rsync_opts+=(--itemize-changes --progress)
  fi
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

push_one() {
  local host="$1"
  local remote_repo
  remote_repo="$(ssh "${host}" 'printf "%s" "${RB_REPO:-$HOME/Projects/robot-bridge}"')"
  rsync "${rsync_opts[@]}" "${excludes[@]}" "${repo_dir}/" "${host}:${remote_repo}/"
}

if [[ "$1" != "auto" ]]; then
  push_one "$1"
  exit 0
fi

# auto mode: collect hosts from the RB_*_SSH env vars, dedupe, skip
# hosts that do not answer.
hosts=()
for var in RB_POLICY_SSH RB_MASTER_SSH RB_ROBOT_SSH RB_SCHEDULER_SSH; do
  value="${!var:-}"
  [[ -z "${value}" ]] && continue
  dup=0
  for h in "${hosts[@]:-}"; do
    [[ "${h}" == "${value}" ]] && dup=1 && break
  done
  [[ "${dup}" -eq 1 ]] && continue
  hosts+=("${value}")
done

if [[ ${#hosts[@]} -eq 0 ]]; then
  echo "auto: no RB_*_SSH env vars set" >&2
  exit 2
fi

failed=()
for host in "${hosts[@]}"; do
  if ! ssh -o BatchMode=yes -o ConnectTimeout=5 "${host}" true 2>/dev/null; then
    echo "auto: ${host} unreachable, skipping" >&2
    failed+=("${host}")
    continue
  fi
  echo "=== push → ${host} ==="
  push_one "${host}"
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "auto: skipped unreachable host(s): ${failed[*]}" >&2
fi
