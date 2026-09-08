#!/usr/bin/env bash
set -euo pipefail
# worktree-local-entry: create_worktree.sh

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

refuse_symlink_components() {
  local path=$1 prefix component
  local -a components

  case "$path" in
    /*) prefix=/; path=${path#/} ;;
    *) path=$PWD/$path; prefix=/; path=${path#/} ;;
  esac
  IFS=/ read -r -a components <<< "$path"
  for component in "${components[@]}"; do
    case "$component" in
      ''|.) continue ;;
      ..) prefix=$(dirname -- "$prefix") ;;
      *)
        [[ "$prefix" == / ]] && prefix=/$component || prefix=$prefix/$component
        [[ ! -L "$prefix" ]] || die "path component is a symlink; refusing to follow: $prefix"
        ;;
    esac
  done
}

usage() {
  cat <<'EOF'
Usage:
  bash scripts/worktree_env/create_worktree_env.sh --workspace DIR [options]

Creates an isolated robot-bridge worktree, links audited shared artifacts, and
installs its own Python 3.11 environment. No GPU operation is performed.

Options:
  --workspace PATH    Target workspace directory (required)
  --ref REF           Source git ref or commit (default: HEAD)
  --branch NAME       Worktree branch (default: derived from workspace)
  --detached          Create a detached worktree for review
  --source-root PATH  Source/code and shared-artifact root override
  --uv PATH           uv executable (default: uv from PATH)
  --python PATH       standalone CPython 3.11 executable (required)
  --cache-dir PATH    uv cache directory (default: uv cache dir)
  -h, --help          Show this help
EOF
}

WORKSPACE_ARG=
REF=HEAD
BRANCH=
DETACHED=0
SOURCE_ROOT_ARG=
UV=uv
PYTHON=
CACHE_DIR=

while (($#)); do
  case "$1" in
    --workspace)
      (($# >= 2)) || die "--workspace requires a value"
      WORKSPACE_ARG=$2
      shift 2
      ;;
    --ref)
      (($# >= 2)) || die "--ref requires a value"
      REF=$2
      shift 2
      ;;
    --branch)
      (($# >= 2)) || die "--branch requires a value"
      BRANCH=$2
      shift 2
      ;;
    --detached)
      DETACHED=1
      shift
      ;;
    --source-root)
      (($# >= 2)) || die "--source-root requires a value"
      SOURCE_ROOT_ARG=$2
      shift 2
      ;;
    --uv)
      (($# >= 2)) || die "--uv requires a value"
      UV=$2
      shift 2
      ;;
    --python)
      (($# >= 2)) || die "--python requires a value"
      PYTHON=$2
      shift 2
      ;;
    --cache-dir)
      (($# >= 2)) || die "--cache-dir requires a value"
      CACHE_DIR=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *) die "unknown option: $1" ;;
  esac
done

[[ -n "$WORKSPACE_ARG" ]] || die "--workspace is required"
[[ -n "$PYTHON" ]] || die "--python is required"

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ -n "$SOURCE_ROOT_ARG" ]]; then
  SOURCE_ROOT=$(CDPATH= cd -- "$SOURCE_ROOT_ARG" && pwd -P) \
    || die "source root does not exist: $SOURCE_ROOT_ARG"
  SHARED_ROOT=$SOURCE_ROOT
else
  SOURCE_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel) \
    || die "not inside a robot-bridge git worktree"
  SOURCE_ROOT=$(CDPATH= cd -- "$SOURCE_ROOT" && pwd -P)
  GIT_COMMON_DIR=$(git -C "$SOURCE_ROOT" rev-parse --path-format=absolute --git-common-dir) \
    || die "cannot locate the robot-bridge common git directory"
  SHARED_ROOT=$(CDPATH= cd -- "$(dirname -- "$GIT_COMMON_DIR")" && pwd -P) \
    || die "cannot resolve the primary robot-bridge repository: $GIT_COMMON_DIR"
fi

[[ "$(git -C "$SOURCE_ROOT" rev-parse --show-toplevel 2>/dev/null)" == "$SOURCE_ROOT" ]] \
  || die "not a valid robot-bridge source worktree: $SOURCE_ROOT"
[[ "$(git -C "$SHARED_ROOT" rev-parse --show-toplevel 2>/dev/null)" == "$SHARED_ROOT" ]] \
  || die "not a valid robot-bridge shared-artifact repository: $SHARED_ROOT"

LOCAL_ROOT=$SHARED_ROOT/.local
LOCAL_ENTRY=$LOCAL_ROOT/create_worktree.sh
refuse_symlink_components "$LOCAL_ROOT"
[[ -d "$LOCAL_ROOT" && ! -L "$LOCAL_ROOT" ]] \
  || die "source .local directory is missing: $LOCAL_ROOT"
[[ -f "$LOCAL_ENTRY" && ! -L "$LOCAL_ENTRY" && -x "$LOCAL_ENTRY" ]] \
  || die "source .local entry is missing or not executable: $LOCAL_ENTRY"
[[ -z "$(git -C "$SHARED_ROOT" ls-files -- .local)" ]] \
  || die "source .local has tracked content: $LOCAL_ROOT"
git -C "$SHARED_ROOT" check-ignore -q --no-index -- .local \
  || die "source .local is not gitignored: $LOCAL_ROOT"

refuse_symlink_components "$WORKSPACE_ARG"
if [[ -e "$WORKSPACE_ARG" && ! -d "$WORKSPACE_ARG" ]]; then
  die "workspace target is not a directory: $WORKSPACE_ARG"
fi
WORKSPACE_ROOT=$(mkdir -p -- "$WORKSPACE_ARG" && CDPATH= cd -- "$WORKSPACE_ARG" && pwd -P)
WORKSPACE_ID=${WORKSPACE_ROOT##*/}
WORKSPACE_PARENT=${WORKSPACE_ROOT%/*}
WORKSPACE_PARENT_ID=${WORKSPACE_PARENT##*/}
WORKTREE_ROOT=$WORKSPACE_ROOT/robot-bridge
refuse_symlink_components "$WORKTREE_ROOT"
[[ ! -e "$WORKTREE_ROOT" && ! -L "$WORKTREE_ROOT" ]] \
  || die "target worktree already exists; choose a new workspace: $WORKTREE_ROOT"
case "$WORKTREE_ROOT/" in
  "$SOURCE_ROOT/"*|"$SHARED_ROOT/"*) die "target worktree must be outside the source repositories" ;;
esac

SOURCE_REF=$(git -C "$SOURCE_ROOT" rev-parse --verify "$REF^{commit}") \
  || die "source ref is not a commit: $REF"
if ((DETACHED)); then
  BRANCH=
else
  BRANCH_SLUG=$(printf '%s-%s' "$WORKSPACE_PARENT_ID" "$WORKSPACE_ID" \
    | sed 's/[^A-Za-z0-9._-]/-/g; s/^-*//; s/-*$//')
  [[ -n "$BRANCH_SLUG" ]] || die "workspace path cannot derive a branch name"
  BRANCH=${BRANCH:-codex/$BRANCH_SLUG}
  git check-ref-format --branch "$BRANCH" >/dev/null 2>&1 \
    || die "invalid worktree branch: $BRANCH"
  if git -C "$SOURCE_ROOT" show-ref --verify --quiet "refs/heads/$BRANCH"; then
    die "branch already exists; choose a new workspace or --branch: $BRANCH"
  fi
fi

if [[ "$UV" == */* ]]; then
  [[ -x "$UV" ]] || die "uv is not executable: $UV"
else
  command -v "$UV" >/dev/null 2>&1 || die "uv was not found on PATH: $UV"
fi
[[ -x "$PYTHON" ]] || die "python is not executable: $PYTHON"
PYTHON_VERSION=$("$PYTHON" -c 'import platform, sys; sys.prefix == sys.base_prefix or sys.exit("existing venv is not a standalone interpreter"); print(platform.python_implementation() + " " + platform.python_version())') \
  || die "cannot execute python: $PYTHON"
[[ "$PYTHON_VERSION" == "CPython 3.11."* ]] \
  || die "expected standalone CPython 3.11, got $PYTHON_VERSION: $PYTHON"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum is required"
"$UV" --version
if [[ -z "$CACHE_DIR" ]]; then
  CACHE_DIR=$("$UV" cache dir) || die "failed to resolve uv cache directory"
fi
[[ -n "$CACHE_DIR" ]] || die "uv cache directory is empty"
mkdir -p -- "$CACHE_DIR"

resolve_shared_path() {
  local source_path=$1 expected=${2:-path}
  SHARED_REALPATH=$(realpath -e -- "$source_path" 2>/dev/null) \
    || die "shared source path is missing, dangling, or cyclic: $source_path"
  [[ "$expected" != dir || -d "$SHARED_REALPATH" ]] \
    || die "shared source path is not a directory: $source_path"
}

ensure_shared_entry() {
  local relative_path=$1 source_path=$SHARED_ROOT/$1 tracked
  refuse_symlink_components "$(dirname -- "$source_path")"
  if [[ -e "$source_path" || -L "$source_path" ]]; then
    resolve_shared_path "$source_path" dir
  fi
  tracked=$(git -C "$SHARED_ROOT" ls-files -- "$relative_path" "$relative_path/")
  [[ -z "$tracked" ]] || die "shared robot-bridge entry has tracked content: $source_path"
  if ! git -C "$SHARED_ROOT" check-ignore -q --no-index -- "$relative_path" \
      && ! git -C "$SHARED_ROOT" check-ignore -q --no-index -- "$relative_path/"; then
    die "shared robot-bridge entry is not gitignored: $source_path"
  fi
  if [[ ! -e "$source_path" && ! -L "$source_path" ]]; then
    [[ -d "$(dirname -- "$source_path")" ]] \
      || die "parent of shared robot-bridge entry is missing: $source_path"
    mkdir -- "$source_path"
    printf 'created shared robot-bridge entry: %s\n' "$source_path"
  fi
}

readonly ROBOT_BRIDGE_SHARED_ENTRIES=(logs eval_result)
for relative_path in "${ROBOT_BRIDGE_SHARED_ENTRIES[@]}"; do
  ensure_shared_entry "$relative_path"
done

printf 'shared robot-bridge entries:\n'
for relative_path in "${ROBOT_BRIDGE_SHARED_ENTRIES[@]}"; do
  printf '  %s -> %s\n' "$relative_path" "$SHARED_ROOT/$relative_path"
done

if ((DETACHED)); then
  git -C "$SOURCE_ROOT" worktree add --detach "$WORKTREE_ROOT" "$SOURCE_REF"
else
  git -C "$SOURCE_ROOT" worktree add -b "$BRANCH" "$WORKTREE_ROOT" "$SOURCE_REF"
fi

LOCKFILE=$WORKTREE_ROOT/uv.lock
git -C "$WORKTREE_ROOT" ls-files --error-unmatch uv.lock >/dev/null 2>&1 \
  || die "source ref must track uv.lock: $SOURCE_REF"
[[ -f "$LOCKFILE" && ! -L "$LOCKFILE" ]] \
  || die "source ref has no regular uv.lock: $LOCKFILE"
"$UV" --cache-dir "$CACHE_DIR" --directory "$WORKTREE_ROOT" lock --check --python "$PYTHON" \
  || die "uv.lock does not match pyproject.toml in source ref: $SOURCE_REF"
LOCK_HASH=$(sha256sum -- "$LOCKFILE" | awk '{print $1}')

link_shared_path() {
  local relative_path=$1 source_path=$SHARED_ROOT/$1 target_path=$WORKTREE_ROOT/$1
  refuse_symlink_components "$target_path"
  [[ ! -e "$target_path" && ! -L "$target_path" ]] \
    || die "existing path is protected: $target_path"
  mkdir -p -- "$(dirname -- "$target_path")"
  ln -s -- "$source_path" "$target_path"
  printf 'link %s -> %s\n' "$target_path" "$source_path"
}

link_local_path() {
  local target_path=$WORKTREE_ROOT/.local
  refuse_symlink_components "$target_path"
  [[ ! -e "$target_path" && ! -L "$target_path" ]] \
    || die "existing path is protected: $target_path"
  ln -s -- "$LOCAL_ROOT" "$target_path"
  printf 'link %s -> %s\n' "$target_path" "$LOCAL_ROOT"
}

link_local_path
for relative_path in "${ROBOT_BRIDGE_SHARED_ENTRIES[@]}"; do
  link_shared_path "$relative_path"
done

VENV_ROOT=$WORKTREE_ROOT/.venv
[[ ! -e "$VENV_ROOT" && ! -L "$VENV_ROOT" ]] || die "target .venv already exists: $VENV_ROOT"
"$UV" --cache-dir "$CACHE_DIR" venv --python "$PYTHON" "$VENV_ROOT"
VIRTUAL_ENV="$VENV_ROOT" "$UV" --cache-dir "$CACHE_DIR" --directory "$WORKTREE_ROOT" \
  sync --frozen --active --link-mode hardlink --extra dev

"$VENV_ROOT/bin/python" - "$CACHE_DIR" "$VENV_ROOT" <<'PY'
from pathlib import Path
import os
import sys
import tempfile

cache_dir = Path(sys.argv[1])
venv_dir = Path(sys.argv[2])
with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".worktree-hardlink-", delete=False) as handle:
    source = Path(handle.name)
probe = venv_dir / ".uv-hardlink-probe"
try:
    os.link(source, probe)
    source_stat = source.stat()
    probe_stat = probe.stat()
    if (source_stat.st_dev, source_stat.st_ino) != (probe_stat.st_dev, probe_stat.st_ino):
        raise SystemExit("uv hardlink probe inode mismatch")
    print(f"hardlink=PASS st_dev={source_stat.st_dev} inode={source_stat.st_ino}")
finally:
    probe.unlink(missing_ok=True)
    source.unlink(missing_ok=True)
PY

"$UV" --cache-dir "$CACHE_DIR" pip check --python "$VENV_ROOT/bin/python"

printf 'created robot-bridge worktree: %s\n' "$WORKTREE_ROOT"
printf 'source commit: %s\n' "$SOURCE_REF"
printf 'python: %s (%s)\n' "$PYTHON" "$PYTHON_VERSION"
printf 'uv cache: %s\n' "$CACHE_DIR"
printf 'lockfile sha256: %s\n' "$LOCK_HASH"
printf 'editable source: %s\n' "$WORKTREE_ROOT"
printf 'next: run CPU basic check: %s scripts/worktree_env_smoke.py\n' "$VENV_ROOT/bin/python"
