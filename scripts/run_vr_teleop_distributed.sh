#!/usr/bin/env bash
#
# run_vr_teleop_distributed.sh — distributed VR teleop launcher (scheme A).
#
# PC Service + VR server run on the VR host (with PICO, same LAN).
# robot server + teleop run on this host (robot machine, connected to the arm).
# teleop connects to: VR host:9100 (remote) + localhost:9946 (local).
#
# Prerequisites (must be installed on each host already — this script only
# starts services, it does NOT deploy):
#   VR host:   ~/Projects/XRoboToolkit-PC-Service  +  ~/Projects/XRoboToolkit-PC-Service-Pybind
#              ~/Projects/sdk_robot/.venv  (has xrt + robot_bridge, for vr.server)
#              ~/Projects/robot-bridge     (code)
#              PICO paired & on the same WiFi/LAN as the VR host
#   This host: ~/Projects/robot-bridge     (code)
#              ~/Projects/sdk_robot/.venv  (has x2robot + robot_bridge, for robot.server)
#              x1pro.yaml sdk_url pointing at the arm (x2://127.0.0.1:50051 or arm IP)
#
# Usage (run ON THE ROBOT MACHINE):
#   bash scripts/run_vr_teleop_distributed.sh --vr-host x1pro-vr
#   bash scripts/run_vr_teleop_distributed.sh --vr-host x1pro-vr --mode takeover --scale 0.5
#   bash scripts/run_vr_teleop_distributed.sh --vr-host x1pro-vr --rot-scale 0
#   bash scripts/run_vr_teleop_distributed.sh --vr-host x1pro-vr --no-teleop   # services only
#
# Logs: /tmp/vr_teleop_logs/ on each host.

set -o pipefail

# ----------------------------- Config (edit) -------------------------------
ROBOT_BRIDGE_DIR=/home/xr/Projects/robot-bridge
SDK_VENV=/home/xr/Projects/sdk_robot/.venv            # has x2robot + robot_bridge (robot.server)
RB_VENV=/home/xr/Projects/robot-bridge/.venv          # has robot_bridge only (teleop client)
ROBOT_CONFIG="$ROBOT_BRIDGE_DIR/configs/robot_controllers/x1pro.yaml"

# VR host paths (must match what's installed there)
VR_ROBOT_BRIDGE_DIR='~/Projects/robot-bridge'
VR_SDK_VENV='~/Projects/sdk_robot/.venv'               # has xrt + robot_bridge (vr.server)
VR_PC_SERVICE_DIR='~/Projects/XRoboToolkit-PC-Service/RoboticsService/bin'
VR_SDK_LIB_PATH="$VR_PC_SERVICE_DIR:$VR_PC_SERVICE_DIR/lib:$VR_PC_SERVICE_DIR/SDK/x64"

VR_PORT=9100
ROBOT_PORT=9946          # local robot server
SCALE=1.0
ROT_SCALE=1.0
MODE=teleop              # teleop | takeover
POLICY_URL="ws://172.16.12.22:8946"
LATENCY_STEP=4
RUN_CLIENT=1
ROBOT_SDK_URL=""
LOG_DIR=/tmp/vr_teleop_logs
VR_HOST=""

# ----------------------------- Args ----------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --vr-host)       VR_HOST="$2"; shift 2;;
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
run_vr_teleop_distributed.sh — distributed VR teleop (scheme A).

Run ON THE ROBOT MACHINE. PC Service + VR server start on --vr-host (remote,
with PICO); robot server + teleop start here.

Modes:
  --mode teleop     pure VR teleop (default)
  --mode takeover   autonomous <-> VR-teleop switching (needs policy server)

Options:
  --vr-host HOST        SSH host where PC Service + VR server run (required)
  --scale VAL           PICO->robot position scale (default 1.0)
  --rot-scale VAL       wrist rotation scale (default 1.0; 0 disables wrist)
  --policy-url URL      policy server URL (takeover; default ws://172.16.12.22:8946)
  --latency-step N      async pipeline latency steps (takeover; default 4)
  --no-teleop           only start services, don't run teleop
  --robot-sdk-url URL   override x1pro sdk_url (default: config value)
  --vr-port N           VR server port (default 9100)
  --robot-port N        robot server port (default 9946)

Logs: /tmp/vr_teleop_logs/{pc_service,vr_server}.log on VR host;
      /tmp/vr_teleop_logs/robot_server.log on this host.
EOF
      exit 0;;
    *) echo "unknown arg: $1" >&2; exit 1;;
  esac
done

if [[ -z "$VR_HOST" ]]; then
  echo "Error: --vr-host is required (the SSH host running PC Service + VR server)" >&2
  exit 2
fi

SDK_PY="$SDK_VENV/bin/python"
RB_PY="$RB_VENV/bin/python"
VR_URL="ws://$VR_HOST:$VR_PORT"        # remote VR server (on VR host)
ROBOT_URL="ws://localhost:$ROBOT_PORT"  # local robot server
PIDS=()
VR_TUNNEL_SOCK="/tmp/rb-vr-tun-$$.sock"

log() { printf '\033[1;34m[run_vr_teleop_d]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; }

cleanup() {
  log "stopping services..."
  # Local robot server (SIGINT for clean worker join)
  for pid in "${PIDS[@]}"; do
    [[ -n "$pid" ]] && kill -INT "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in "${PIDS[@]}"; do
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
  done
  # Remote VR host: stop PC Service + VR server via the SSH tunnel (PID file).
  if [[ -n "$VR_HOST" ]]; then
    log "stopping remote services on $VR_HOST..."
    ssh -o ConnectTimeout=5 "$VR_HOST" \
      "pkill -f 'robot_bridge.vr.server' 2>/dev/null; \
       pkill -f RoboticsServiceProcess 2>/dev/null; true" 2>/dev/null || true
  fi
  # Close the persistent SSH tunnel used for remote port-watching.
  [[ -S "$VR_TUNNEL_SOCK" ]] && ssh -S "$VR_TUNNEL_SOCK" -O exit "$VR_HOST" 2>/dev/null || true
  rm -f "$VR_TUNNEL_SOCK"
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
      log "$name ready ($host:$port)"
      return 0
    fi
    sleep 1; ((i++))
  done
  err "$name did not come up on $host:$port within ${timeout}s"
  return 1
}

mkdir -p "$LOG_DIR"

# ----------------------------- 1. Remote: PC Service + VR server -----------
# One SSH call starts both on the VR host in the background, writing logs to
# /tmp/vr_teleop_logs there. We don't wait on the SSH channel — it returns
# immediately after launching (nohup + disown).
log "starting PC Service + VR server on $VR_HOST (remote)..."
ssh -o BatchMode=yes -o ConnectTimeout=10 "$VR_HOST" "bash -s" <<REMOTE_EOF
set -o pipefail
mkdir -p /tmp/vr_teleop_logs
cd "$VR_ROBOT_BRIDGE_DIR"

# PC Service
cd "$VR_PC_SERVICE_DIR"
export DISPLAY=:0
export LD_LIBRARY_PATH="$VR_SDK_LIB_PATH:\${LD_LIBRARY_PATH:-}"
nohup ./RoboticsServiceProcess > /tmp/vr_teleop_logs/pc_service.log 2>&1 &
sleep 3
if ! pgrep -f RoboticsServiceProcess >/dev/null 2>&1; then
  echo "PC Service failed to start; see /tmp/vr_teleop_logs/pc_service.log" >&2
  exit 1
fi

# VR server (binds port only after xrt.init() succeeds -> implies PC Service + PICO up)
cd "$VR_ROBOT_BRIDGE_DIR"
export LD_LIBRARY_PATH="$VR_SDK_LIB_PATH"
nohup "$VR_SDK_VENV/bin/python" -m robot_bridge.vr.server --host 0.0.0.0 --port "$VR_PORT" \
  > /tmp/vr_teleop_logs/vr_server.log 2>&1 &
disown -h
REMOTE_EOF
# Note: the heredoc SSH returns once the remote script backgrounds both procs.

# Open a persistent SSH tunnel so remote /dev/tcp checks work from here.
ssh -o BatchMode=yes -M -S "$VR_TUNNEL_SOCK" -fN "$VR_HOST" 2>/dev/null || true

wait_for_port "$VR_HOST" "$VR_PORT" "VR server (remote)" 40 || {
  err "VR server on $VR_HOST:$VR_PORT not up. Check there: ssh $VR_HOST 'tail /tmp/vr_teleop_logs/{pc_service,vr_server}.log'"
  exit 1
}

# ----------------------------- 2. Local: robot server ---------------------
log "starting robot server (port $ROBOT_PORT) on this host..."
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

log "all services up."
log "  VR server  : $VR_URL  (on $VR_HOST)"
log "  robot server: $ROBOT_URL  (local)"
log "  logs: this host $LOG_DIR/robot_server.log | $VR_HOST:/tmp/vr_teleop_logs/{pc_service,vr_server}.log"

# ----------------------------- 3. Client (teleop) -------------------------
if [[ "$RUN_CLIENT" -eq 1 ]]; then
  cd "$ROBOT_BRIDGE_DIR"
  if [[ "$MODE" == "takeover" ]]; then
    log "starting VR takeover (policy=$POLICY_URL).  A=auto B=teleop Y=idle X=record  Ctrl+C=quit"
    "$RB_PY" -m robot_bridge.scheduler.openpi_sm2sm_async_vr_takeover \
      --policy-url "$POLICY_URL" \
      --robot-url "$ROBOT_URL" \
      --vr-url "$VR_URL" \
      --scale "$SCALE" \
      --latency-step "$LATENCY_STEP"
  else
    log "starting teleop (scale=$SCALE rot_scale=$ROT_SCALE).  grip=arm  trigger=gripper  Ctrl+C=quit"
    "$RB_PY" -m robot_bridge.scheduler.vr_x1pro_teleop \
      --vr-url "$VR_URL" --robot-url "$ROBOT_URL" --scale "$SCALE" --rot-scale "$ROT_SCALE"
  fi
  log "client exited."
else
  log "--no-teleop: services running. Ctrl+C to stop all (local + remote)."
  wait
fi
