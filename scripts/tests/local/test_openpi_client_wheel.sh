#!/usr/bin/env bash
# Build the reviewed openpi-client package and prove its scheduler-only wheel
# installation in a fresh local virtual environment. No robot or GPU is used.
set -euo pipefail

usage() {
  cat <<'USAGE_EOF'
Usage:
  bash scripts/tests/local/test_openpi_client_wheel.sh \
    --openpi-root /path/to/openpi \
    --openpi-commit <reviewed-openpi-commit> [--python /path/to/python]

The OpenPI worktree may carry an equivalent cherry-pick. In that case its
packages/openpi-client tree must exactly match --openpi-commit. The test builds
both wheels, installs only their MemoryContext runtime dependencies into a
fresh /tmp venv, and asserts that no OpenPI training/JAX/Torch package appears.
USAGE_EOF
}

openpi_root=
openpi_commit=
python_bin=
while (($#)); do
  case "$1" in
    --openpi-root) openpi_root=${2:-}; shift 2 ;;
    --openpi-commit) openpi_commit=${2:-}; shift 2 ;;
    --python) python_bin=${2:-}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$openpi_root" && -n "$openpi_commit" ]] || { usage >&2; exit 2; }
openpi_root=$(realpath -e -- "$openpi_root")
[[ -d "$openpi_root/.git" || -f "$openpi_root/.git" ]] || {
  echo "not an OpenPI git worktree: $openpi_root" >&2
  exit 2
}
[[ -n "$(git -C "$openpi_root" rev-parse --verify "$openpi_commit^{commit}" 2>/dev/null)" ]] || {
  echo "OpenPI commit is unavailable: $openpi_commit" >&2
  exit 2
}
if [[ -n "$(git -C "$openpi_root" status --porcelain --untracked-files=all -- packages/openpi-client)" ]]; then
  echo "packages/openpi-client has uncommitted source changes" >&2
  exit 1
fi
expected_tree=$(git -C "$openpi_root" rev-parse "$openpi_commit:packages/openpi-client")
working_tree=$(git -C "$openpi_root" rev-parse HEAD:packages/openpi-client)
[[ "$expected_tree" == "$working_tree" ]] || {
  echo "packages/openpi-client at HEAD differs from reviewed $openpi_commit" >&2
  exit 1
}

repo_root=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
if [[ -z "$python_bin" ]]; then
  python_bin="$openpi_root/.venv/bin/python"
fi
[[ -x "$python_bin" ]] || { echo "Python is not executable: $python_bin" >&2; exit 2; }
command -v uv >/dev/null || { echo "uv is required to build the two wheels" >&2; exit 2; }

work_dir=$(mktemp -d "${TMPDIR:-/tmp}/openpi-client-wheel.XXXXXX")
cleanup() {
  # The directory came from mktemp above; delete it on every exit so wheel and
  # venv artifacts never leak into the repository or deployment machine.
  [[ -d "${work_dir:-}" ]] && find "$work_dir" -depth -delete
}
trap cleanup EXIT

uv build --wheel --out-dir "$work_dir/dist" "$repo_root"
uv build --wheel --out-dir "$work_dir/dist" "$openpi_root/packages/openpi-client"

"$python_bin" -m venv "$work_dir/venv"
clean_py="$work_dir/venv/bin/python"
"$clean_py" -m pip install --disable-pip-version-check --only-binary=:all: 'numpy<2.0.0' 'PyYAML>=6.0'
"$clean_py" -m pip install --disable-pip-version-check --no-deps "$work_dir/dist/robot_bridge-"*.whl
RB_PY="$clean_py" bash "$repo_root/scripts/deployment/install_openpi_client.sh" \
  "$work_dir/dist/openpi_client-"*.whl

"$clean_py" - <<'CLEAN_ENV_ASSERT_EOF'
import importlib.util
from pathlib import Path

from robot_bridge.scheduler.memory_context import MemoryContext

for package in ("jax", "torch", "openpi"):
    if importlib.util.find_spec(package) is not None:
        raise RuntimeError(f"clean scheduler environment unexpectedly imports {package}")

module = Path(MemoryContext.__module__.replace(".", "/"))
print(f"clean wheel environment passed (MemoryContext module={module})")
CLEAN_ENV_ASSERT_EOF

echo "openpi-client wheel installation test passed (OpenPI source tree $expected_tree)"
