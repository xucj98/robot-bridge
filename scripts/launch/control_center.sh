#!/usr/bin/env bash
# Start the local Policy Manager and Launcher as one control-plane stack.
#
# Both programs remain separate systemd user services: a crash or restart in
# one control plane doesn't take the other down.  The Launcher page (:8200)
# is the landing page and links to Policy Manager (:8100) and Scheduler UI.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/launch/control_center.sh [start|stop|restart|status|logs|open]

  start     install/update both user units, start them, then open :8200 (default)
  stop      stop both control-plane services; remote bridge/scheduler tmux stays up
  restart   update units and restart both; managed policy instances will stop
  status    show service and page status
  logs      follow logs for both services (Ctrl-C to leave)
  open      open the Launcher landing page, or print its URL on a headless host
EOF
}

action="${1:-start}"
if [[ $# -gt 1 ]]; then
  usage
  exit 2
fi

case "$action" in
  start|stop|restart|status|logs|open) ;;
  -h|--help|help) usage; exit 0 ;;
  *) echo "Unknown action: $action" >&2; usage; exit 2 ;;
esac

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
env_file="${RB_ENV_FILE:-$HOME/.robot_bridge_env.sh}"

if [[ -r "$env_file" ]]; then
  # shellcheck disable=SC1090  # deployment-specific path by design
  source "$env_file"
fi

repo="${RB_REPO:-$repo_root}"
python_bin="${RB_PY:-$HOME/Projects/openpi/.venv/bin/python}"
manager_port="${RB_POLICY_MANAGER_PORT:-8100}"
launcher_port="${RB_LAUNCHER_PORT:-8200}"
policy_port="${RB_POLICY_PORT:-8946}"
unit_dir="$HOME/.config/systemd/user"
manager_unit="rb-policy-manager.service"
launcher_unit="rb-launcher.service"

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

die() { echo "Error: $*" >&2; exit 1; }

validate_port() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[0-9]+$ ]] && (( value >= 1 && value <= 65535 )) \
    || die "$name must be an integer from 1 to 65535 (got: $value)"
}

unit_active() {
  systemctl --user is-active --quiet "$1" 2>/dev/null
}

port_listening() {
  ss -H -ltn "sport = :$1" 2>/dev/null | grep -q .
}

http_ready() {
  curl -fsS --max-time 2 "$1" >/dev/null 2>&1
}

wait_http() {
  local label="$1" url="$2" unit="$3" deadline=$((SECONDS + 90))
  while (( SECONDS < deadline )); do
    if http_ready "$url"; then
      echo "✓ $label ready: $url"
      return 0
    fi
    if ! unit_active "$unit"; then
      echo "✗ $label exited before becoming ready" >&2
      systemctl --user status "$unit" --no-pager -n 30 >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "✗ $label did not become ready within 90s" >&2
  systemctl --user status "$unit" --no-pager -n 30 >&2 || true
  return 1
}

page_host() {
  local host
  host="$(hostname -I 2>/dev/null | awk '{print $1}')"
  printf '%s' "${host:-127.0.0.1}"
}

print_urls() {
  local host
  host="$(page_host)"
  echo "Launcher:      http://$host:$launcher_port/"
  echo "Policy Manager: http://$host:$manager_port/"
}

open_landing_page() {
  local local_url="http://127.0.0.1:$launcher_port/"
  if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null; then
    xdg-open "$local_url" >/dev/null 2>&1 &
    echo "Opened $local_url"
  else
    echo "No desktop browser detected; open this URL from a browser:"
    print_urls
  fi
}

check_paths() {
  validate_port RB_POLICY_MANAGER_PORT "$manager_port"
  validate_port RB_LAUNCHER_PORT "$launcher_port"
  validate_port RB_POLICY_PORT "$policy_port"
  [[ -d "$repo/.git" ]] || die "robot-bridge repository not found: $repo"
  [[ -x "$python_bin" ]] || die "Python is not executable: $python_bin"
  command -v systemctl >/dev/null || die "systemctl is required"
  command -v curl >/dev/null || die "curl is required"
  command -v ss >/dev/null || die "ss is required"
}

check_conflicts() {
  if ! unit_active "$manager_unit"; then
    if command -v tmux >/dev/null && tmux has-session -t rb_policy_manager 2>/dev/null; then
      die "tmux session rb_policy_manager is already running; stop it before using systemd"
    fi
    if command -v tmux >/dev/null && tmux has-session -t rb_policy 2>/dev/null; then
      die "standalone tmux session rb_policy is still present; stop it before Policy Manager"
    fi
    if port_listening "$policy_port"; then
      die "policy port $policy_port is already occupied outside Policy Manager"
    fi
    if port_listening "$manager_port"; then
      die "Policy Manager port $manager_port is already occupied"
    fi
  fi

  if ! unit_active "$launcher_unit" && port_listening "$launcher_port"; then
    die "Launcher port $launcher_port is already occupied"
  fi
}

install_units() {
  mkdir -p "$unit_dir"
  install -m 0644 "$repo/scripts/deployment/$manager_unit" "$unit_dir/$manager_unit"
  install -m 0644 "$repo/scripts/deployment/$launcher_unit" "$unit_dir/$launcher_unit"
  systemctl --user daemon-reload
}

start_stack() {
  check_paths
  check_conflicts
  install_units
  systemctl --user enable "$manager_unit" "$launcher_unit" >/dev/null
  systemctl --user start "$manager_unit"
  wait_http "Policy Manager" "http://127.0.0.1:$manager_port/" "$manager_unit"
  systemctl --user start "$launcher_unit"
  wait_http "Launcher" "http://127.0.0.1:$launcher_port/" "$launcher_unit"
  loginctl enable-linger "$USER" >/dev/null 2>&1 \
    || echo "Warning: linger is disabled; run 'sudo loginctl enable-linger $USER' for boot startup." >&2
  open_landing_page
}

status_stack() {
  local failed=0
  for spec in \
    "$manager_unit|Policy Manager|http://127.0.0.1:$manager_port/" \
    "$launcher_unit|Launcher|http://127.0.0.1:$launcher_port/"; do
    IFS='|' read -r unit label url <<< "$spec"
    if unit_active "$unit"; then
      if http_ready "$url"; then
        echo "✓ $label: running and reachable"
      else
        echo "△ $label: service active, page not ready"
        failed=1
      fi
    else
      echo "○ $label: stopped"
      failed=1
    fi
  done
  print_urls
  return "$failed"
}

case "$action" in
  start)
    start_stack
    ;;
  stop)
    echo "Stopping Policy Manager also stops all policy instances it owns."
    systemctl --user stop "$launcher_unit" "$manager_unit" 2>/dev/null || true
    echo "Control center stopped. Remote master/robot/scheduler tmux sessions were not changed."
    ;;
  restart)
    check_paths
    check_conflicts
    install_units
    echo "Restarting Policy Manager stops all policy instances it owns."
    systemctl --user enable "$manager_unit" "$launcher_unit" >/dev/null
    systemctl --user restart "$manager_unit"
    wait_http "Policy Manager" "http://127.0.0.1:$manager_port/" "$manager_unit"
    systemctl --user restart "$launcher_unit"
    wait_http "Launcher" "http://127.0.0.1:$launcher_port/" "$launcher_unit"
    open_landing_page
    ;;
  status)
    status_stack
    ;;
  logs)
    exec journalctl --user -u "$manager_unit" -u "$launcher_unit" -n 100 -f
    ;;
  open)
    open_landing_page
    ;;
esac
