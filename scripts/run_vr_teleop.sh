#!/usr/bin/env bash
#
# run_vr_teleop.sh — one-shot launcher for VR teleop on the Orin (robot onboard PC).
#
# Starts, in order:
#   1. PC Service            (PICO backend; xrt depends on it)
#   2. robot-bridge robot server   (x2robot, TCP 9946 — aligned with colleague)
#   3. robot-bridge VR server      (xrt, TCP 9100)
# Then runs a client in the foreground:
#   --mode teleop    : pure VR teleop (vr_x1pro_teleop) — no policy
#   --mode takeover  : autonomous <-> VR-teleop switching (openpi_sm2sm_async_vr_takeover),
#                      also connects to the policy server (--policy-url)
# Ctrl+C stops the client and tears down the three background services.
#
# Usage:
#   bash scripts/run_vr_teleop.sh                              # mode=teleop, scale=1.0
#   bash scripts/run_vr_teleop.sh --mode takeover --scale 0.5
#   bash scripts/run_vr_teleop.sh --mode teleop --scale 0.5 --rot-scale 0
#   bash scripts/run_vr_teleop.sh --no-teleop                  # just start services
#   bash scripts/run_vr_teleop.sh --robot-sdk-url x2://192.168.31.174:50051
#
# Logs go to $LOG_DIR (default /tmp/vr_teleop_logs):
#   pc_service.log  robot_server.log  vr_server.log

set -o pipefail

# ----------------------------- Config (edit) -------------------------------
ROBOT_BRIDGE_DIR=/home/xr/Projects/robot-bridge
SDK_VENV=/home/xr/Projects/sdk_robot/.venv            # has robot_bridge + x2robot + xrt
RB_VENV=/home/xr/Projects/robot-bridge/.venv          # has robot_bridge only (for clients)
PC_SERVICE_DIR=/home/xr/Projects/XRoboToolkit-PC-Service/RoboticsService/bin
SDK_LIB_PATH="$PC_SERVICE_DIR:$PC_SERVICE_DIR/lib:$PC_SERVICE_DIR/SDK/x64"
ROBOT_CONFIG="$ROBOT_BRIDGE_DIR/configs/robot_controllers/x1pro.yaml"

VR_PORT=9100
ROBOT_PORT=9946          # aligned with colleague's run_x1pro_server.sh (9000 is rosbridge)
SCALE=1.0
ROT_SCALE=1.0
MODE=teleop              # teleop | takeover
POLICY_URL="ws://192.168.31.51:8946"
LATENCY_STEP=4           # async pipeline latency steps (takeover/autonomous); 0 = no overlap
RUN_CLIENT=1
ROBOT_SDK_URL=""          # empty = use config's sdk_url
LOG_DIR=/tmp/vr_teleop_logs

# ----------------------------- Args ----------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)          MODE="$2"; shift 2;;
    --scale)         SCALE="$2"; shift 2;;
    --rot-scale)     ROT_SCALE="$2"; shift 2;;
    --policy-url)    POLICY_URL="$2"; shift 2;;
    --latency-step)  LATENCY_STEP="$2"; shift 2;;
    --no-teleop)     RUN_CLIENT=0; shift;;
    --robot-sdk-url) ROBOT_SDK_URL="$2"; shift 2;;
    --vr-port)       VR_PORT="$2"; shift 2;;
    --robot-port)    ROBOT_PORT="$2"; shift 2;;
    -h|--help)
      cat <<EOF
run_vr_teleop.sh — one-shot VR launcher (run on the Orin).

Starts PC Service, robot server (:9946), VR server (:9100), then runs a
client in the foreground. Ctrl+C stops the client and tears down services.

Modes:
  --mode teleop     pure VR teleop (default; no policy needed)
  --mode takeover   autonomous <-> VR-teleop switching (needs policy server)

Options:
  --scale VAL           PICO->robot position scale (default 1.0; try 0.5 first)
  --rot-scale VAL       wrist rotation scale for teleop (default 1.0; 0 disables wrist rotation)
  --policy-url URL      policy server URL (takeover mode; default ws://192.168.31.51:8946)
  --latency-step N      async pipeline latency steps (takeover; default 0)
  --no-teleop           only start the three services, don't run a client
  --robot-sdk-url URL   override x1pro sdk_url (default: config value)
  --vr-port N           VR server port (default 9100)
  --robot-port N        robot server port (default 9946)

Logs: /tmp/vr_teleop_logs/{pc_service,robot_server,vr_server}.log
EOF
      exit 0;;
    *) echo "unknown arg: $1" >&2; exit 1;;
  esac
done

SDK_PY="$SDK_VENV/bin/python"
RB_PY="$RB_VENV/bin/python"
VR_URL="ws://localhost:$VR_PORT"
ROBOT_URL="ws://localhost:$ROBOT_PORT"
PIDS=()
PC_PID=""

log() { printf '\033[1;34m[run_vr_teleop]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; }

cleanup() {
  log "stopping background services (SIGINT for clean shutdown)..."
  # SIGINT lets the robot server join its workers and the VR server call
  # xrt.close(), avoiding orphan-worker / status:2 faults on next start.
  for pid in "${PIDS[@]}"; do
    [[ -n "$pid" ]] && kill -INT "$pid" 2>/dev/null || true
  done
  sleep 3
  # Reap anything that didn't shut down cleanly.
  for pid in "${PIDS[@]}"; do
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
  done
  log "done."
}
trap cleanup EXIT INT TERM

kill_stale_on() {  # port
  fuser -k "${1}/tcp" 2>/dev/null || true
  sleep 1
}

wait_for_port() {  # host port name timeout
  local host="$1" port="$2" name="$3" timeout="${4:-30}" i=0
  while (( i < timeout )); do
    if (exec 3<>"/dev/tcp/$host/$port") 2>/dev/null; then
      exec 3>&- 3<&-
      log "$name ready (port $port)"
      return 0
    fi
    sleep 1; ((i++))
  done
  err "$name did not come up on port $port within ${timeout}s"
  return 1
}

mkdir -p "$LOG_DIR"

# ----------------------------- 1. PC Service -------------------------------
log "starting PC Service ..."
pushd "$PC_SERVICE_DIR" >/dev/null
export DISPLAY=:0
export LD_LIBRARY_PATH="$SDK_LIB_PATH:${LD_LIBRARY_PATH:-}"
./RoboticsServiceProcess >"$LOG_DIR/pc_service.log" 2>&1 &
PC_PID=$!
PIDS+=("$PC_PID")
popd >/dev/null
sleep 3
if ! kill -0 "$PC_PID" 2>/dev/null; then
  # Likely another instance is already running (only one allowed).
  if pgrep -f RoboticsServiceProcess >/dev/null 2>&1; then
    log "PC Service already running; reusing it."
    PC_PID=""
  else
    err "PC Service exited early; see $LOG_DIR/pc_service.log"
    exit 1
  fi
else
  log "PC Service started (pid=$PC_PID)"
fi

# ----------------------------- 2. Robot server -----------------------------
log "starting robot server (port $ROBOT_PORT) ..."
kill_stale_on "$ROBOT_PORT"
overrides=()
[[ -n "$ROBOT_SDK_URL" ]] && overrides=(--overrides "params.sdk_url=$ROBOT_SDK_URL")
(
  cd "$ROBOT_BRIDGE_DIR"
  exec "$SDK_PY" scripts/run_robot_server.py \
    --config "$ROBOT_CONFIG" --host 0.0.0.0 --port "$ROBOT_PORT" "${overrides[@]}"
) >"$LOG_DIR/robot_server.log" 2>&1 &
PIDS+=($!)
wait_for_port 127.0.0.1 "$ROBOT_PORT" "robot server" 60 || exit 1

# ----------------------------- 3. VR server --------------------------------
log "starting VR server (port $VR_PORT) ..."
kill_stale_on "$VR_PORT"
(
  cd "$ROBOT_BRIDGE_DIR"
  export LD_LIBRARY_PATH="$SDK_LIB_PATH"
  exec "$SDK_PY" -m robot_bridge.vr.server --host 0.0.0.0 --port "$VR_PORT"
) >"$LOG_DIR/vr_server.log" 2>&1 &
PIDS+=($!)
# VR server binds the port only after xrt.init() succeeds -> implies PC Service is up.
wait_for_port 127.0.0.1 "$VR_PORT" "VR server" 30 || {
  err "VR server failed (is PC Service up / PICO connected? see $LOG_DIR/vr_server.log)"
  exit 1
}

log "all services up. logs: $LOG_DIR/{pc_service,robot_server,vr_server}.log"

# ----------------------------- 4. Client -----------------------------------
if [[ "$RUN_CLIENT" -eq 1 ]]; then
  cd "$ROBOT_BRIDGE_DIR"
  if [[ "$MODE" == "takeover" ]]; then
    log "starting VR takeover scheduler (policy=$POLICY_URL).  A=auto B=teleop Y=idle X=record  Ctrl+C=quit"
    "$RB_PY" -m robot_bridge.scheduler.openpi_sm2sm_async_vr_takeover \
      --policy-url "$POLICY_URL" \
      --robot-url "$ROBOT_URL" \
      --vr-url "$VR_URL" \
      --scale "$SCALE" \
      --latency-step "$LATENCY_STEP"
  else
    log "starting teleop (scale=$SCALE rot_scale=$ROT_SCALE).  grip=arm  trigger=gripper  axis-click=pause  r=record  Ctrl+C=quit"
    "$RB_PY" -m robot_bridge.scheduler.vr_x1pro_teleop \
      --vr-url "$VR_URL" --robot-url "$ROBOT_URL" --scale "$SCALE" --rot-scale "$ROT_SCALE"
  fi
  log "client exited."
else
  log "--no-teleop: services running in background. Ctrl+C to stop all."
  wait
fi
