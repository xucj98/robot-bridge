#!/usr/bin/env bash
# Install the fixed openpi-client wheel into the scheduler interpreter.
#
# This deliberately accepts a wheel file instead of resolving the public
# package name. MemoryContext only needs openpi_client.memory_config; the
# scheduler already owns its NumPy/PyYAML runtime dependencies.
set -euo pipefail

usage() {
  cat <<'USAGE_EOF'
Usage:
  RB_PY=/path/to/python bash scripts/deployment/install_openpi_client.sh \
    /path/to/openpi_client-*.whl

Install a locally built, reviewed openpi-client wheel into the scheduler
interpreter named by RB_PY. The wheel must come from the approved OpenPI
commit; see docs/reference/memory-v1-scheduler.md for the build command.
USAGE_EOF
}

if [[ $# -ne 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  [[ $# -eq 1 ]] && exit 0
  exit 2
fi

: "${RB_PY:?RB_PY must name the scheduler Python interpreter}"
[[ -x "$RB_PY" ]] || { echo "RB_PY is not executable: $RB_PY" >&2; exit 2; }

wheel=$(realpath -e -- "$1") || { echo "wheel is not a readable file: $1" >&2; exit 2; }
case "$wheel" in
  *.whl) ;;
  *) echo "expected a .whl artifact, got: $wheel" >&2; exit 2 ;;
esac

if ! "$RB_PY" -m pip --version >/dev/null; then
  echo "RB_PY has no pip; use the scheduler virtualenv created by deployment" >&2
  exit 2
fi

# Do not ask an index for openpi-client: an older package with this same name
# may exist there. Existing scheduler dependencies provide NumPy and PyYAML.
"$RB_PY" -m pip install --disable-pip-version-check --no-deps --upgrade --force-reinstall "$wheel"

"$RB_PY" - <<'MEMORY_CONTEXT_SMOKE_EOF'
from pathlib import Path

import openpi_client
from robot_bridge.scheduler.memory_context import MemoryContext

module_path = Path(openpi_client.__file__).resolve()
if "site-packages" not in module_path.parts:
    raise RuntimeError(f"openpi_client did not resolve from the installed wheel: {module_path}")

# This validates the actual scheduler-side import and config binding without
# opening a transport connection or touching a robot.
schema = {
    "schema_version": 1,
    "id": "openpi_client_install_smoke",
    "memory": [
        {
            "name": "phase",
            "domain": {"kind": "categorical", "values": ["initial", "next"]},
            "initial": "initial",
            "reference": {"kind": "series", "key": "phase"},
        }
    ],
    "protocol": {
        "lags": {},
        "input": {
            "train": {
                "phase": {
                    "time": {"anchor": "query", "offset": 0, "stride": 0},
                    "mask": {"kind": "none"},
                }
            },
            "infer": {"phase": {"source": "cache"}},
        },
        "target": {
            "layout": "action_rows",
            "fields": {"phase": {"anchor": "query", "offset": 1, "stride": 1}},
        },
        "representation": {
            "kind": "joint_dense",
            "encoding": {"phase": "one_hot"},
            "normalization": "model_config",
            "loss": {"kind": "joint_action", "weight": 1.0},
            "robot_dim": 14,
            "padded_dim": 16,
        },
        "action": {
            "horizon": 1,
            "robot_target": {"key": "robot", "time": {"anchor": "query", "offset": 0, "stride": 1}},
            "boundary": {"kind": "preserve"},
            "tail": "clamp",
        },
        "execution": {"rows": 1, "completion": "synchronous_rows"},
        "feedback": {"decoders": {}, "updates": {}, "reset": "episode_started"},
    },
}
context = MemoryContext.from_checkpoint_metadata({"memory_config": schema}, robot_dim=14, padded_dim=16)
if context is None:
    raise RuntimeError("MemoryContext was not created for a declared memory_config")
request = {}
context.add_inputs(request)
if request.get("memory_input_ids").tolist() != [0]:
    raise RuntimeError(f"unexpected MemoryContext input IDs: {request!r}")
print(f"openpi-client scheduler smoke passed: {module_path}")
MEMORY_CONTEXT_SMOKE_EOF
