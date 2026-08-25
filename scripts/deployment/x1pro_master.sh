#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/deployment/x1pro_master.sh <ssh-host>
       bash scripts/deployment/x1pro_master.sh --proxy <ssh-host>

Example:
  bash scripts/deployment/x1pro_master.sh x1pro-m
  ALL_PROXY=socks5h://127.0.0.1:7897 bash scripts/deployment/x1pro_master.sh --proxy x1pro-m
EOF
}

proxy_from_env() {
  local raw="${RB_DEPLOY_PROXY:-${ALL_PROXY:-${all_proxy:-}}}"

  if [[ -z "${raw}" ]]; then
    echo "Error: --proxy requires RB_DEPLOY_PROXY, ALL_PROXY, or all_proxy to be set" >&2
    exit 2
  fi

  case "${raw}" in
    socks://*|socks4://*|socks4a://*|socks5://*|socks5h://*)
      raw="${raw#*://}"
      ;;
    *://*)
      echo "Error: --proxy requires a SOCKS proxy, got: ${raw}" >&2
      exit 2
      ;;
  esac

  raw="${raw%%/*}"
  raw="${raw##*@}"

  if [[ "${raw}" != *:* ]]; then
    echo "Error: proxy must resolve to host:port, got: ${raw}" >&2
    exit 2
  fi

  printf '%s\n' "${raw}"
}

proxy=""
if [[ $# -ge 1 && "$1" == "--proxy" ]]; then
  shift
  if [[ $# -eq 1 ]]; then
    proxy="$(proxy_from_env)"
  else
    usage
    exit 2
  fi
fi

if [[ $# -ne 1 ]]; then
  usage
  exit 2
fi

host="$1"
remote_socks_port="17897"
robot_bridge_repo="git@github.com:xucj98/robot-bridge.git"
sdk_robot_repo="git@github.com:X-Square-Robot/sdk_robot.git"
sdk_wheel_url="https://github.com/X-Square-Robot/sdk_robot/releases/download/v1.0.9/x2robot-1.0.9-py3-none-any.whl"
pip_index_url="https://pypi.tuna.tsinghua.edu.cn/simple"
master_port="9948"
sdk_url="x2://127.0.0.1:50051"
sudo_password="123"
control_socket="/tmp/rb-deploy-${host//[^A-Za-z0-9_.-]/_}.sock"
git_ssh_command="ssh -o StrictHostKeyChecking=accept-new"
curl_proxy_args=""

ensure_ssh_agent() {
  local key_path="${HOME}/.ssh/id_ed25519"

  if [[ ! -f "${key_path}" ]]; then
    echo "Error: SSH key not found: ${key_path}"
    exit 1
  fi

  eval "$(ssh-agent -s)" >/dev/null
  ssh-add "${key_path}" >/dev/null
}

cleanup() {
  if [[ -n "${proxy}" ]]; then
    ssh -S "${control_socket}" -O exit "${host}" >/dev/null 2>&1 || true
    rm -f "${control_socket}"
  fi
  ssh-agent -k >/dev/null 2>&1 || true
}
trap cleanup EXIT

ensure_ssh_agent

if [[ -n "${proxy}" ]]; then
  local_socks_host="${proxy%:*}"
  local_socks_port="${proxy##*:}"

  rm -f "${control_socket}"

  # An interrupted deployment can orphan the previous tunnel's sshd,
  # which keeps holding the remote listen port (the local control
  # socket is gone, so the EXIT cleanup never ran).  The listener
  # lives under root's sshd, invisible to a plain-user ss/fuser —
  # kill by port via sudo before binding.
  if ssh "${host}" "ss -ltn | grep -q '127.0.0.1:${remote_socks_port} '"; then
    echo "Port ${remote_socks_port} on ${host} held by a stale tunnel — killing it"
    ssh "${host}" "printf '%s\n' '${sudo_password}' | sudo -S -p '' fuser -k -TERM ${remote_socks_port}/tcp; sleep 1"
  fi

  echo "Starting temporary reverse SOCKS tunnel on ${host}:127.0.0.1:${remote_socks_port}"
  ssh -A -M -S "${control_socket}" -fN \
    -o ExitOnForwardFailure=yes \
    -R "127.0.0.1:${remote_socks_port}:${local_socks_host}:${local_socks_port}" \
    "${host}"

  # Data-path check, not just TCP connect: a local proxy that sends a
  # port to DIRECT can accept the connection yet carry no data (git
  # would hang forever).  The SSH server pushes its banner on connect,
  # so an empty read means a dead data path.
  echo "Checking remote SOCKS data path to ssh.github.com:443"
  ssh "${host}" "timeout 10 nc -X 5 -x 127.0.0.1:${remote_socks_port} ssh.github.com 443 </dev/null | grep -q 'SSH-2.0'" \
    || { echo "Error: SOCKS tunnel connects but carries no data (check the local proxy)"; exit 1; }

  # git over ssh.github.com:443 — local proxies commonly blackhole
  # port 22 (connect succeeds, data doesn't flow).
  git_ssh_command="ssh -o StrictHostKeyChecking=accept-new -o ProxyCommand=\"nc -X 5 -x 127.0.0.1:${remote_socks_port} ssh.github.com 443\""
  curl_proxy_args="--proxy socks5h://127.0.0.1:${remote_socks_port}"
fi

remote_script=$(cat <<EOF
set -euo pipefail

mkdir -p "\$HOME/Projects"
cd "\$HOME/Projects"

git_ssh_command='${git_ssh_command}'

cleanup_stale_deploy_state() {
  echo "Cleaning stale deployment state"
  pkill -f "git.*(robot-bridge|sdk_robot)" >/dev/null 2>&1 || true
  pkill -f "nc -X 5 -x 127[.]0[.]0[.]1:${remote_socks_port}" >/dev/null 2>&1 || true

  local name
  for name in robot-bridge sdk_robot; do
    if [[ -d "\$name/.git" ]] && ! git -C "\$name" rev-parse --verify HEAD >/dev/null 2>&1; then
      echo "Removing incomplete \$name checkout"
      rm -rf "\$name"
    fi
  done
}

clone_or_update() {
  local name="\$1"
  local url="\$2"

  if [[ -d "\$name/.git" ]]; then
    echo "Updating \$name"
    git -C "\$name" remote set-url origin "\$url"
    GIT_SSH_COMMAND="\$git_ssh_command" git -C "\$name" fetch --progress --prune origin main
    git -C "\$name" reset --hard
    git -C "\$name" clean -fdx -e .venv/
    git -C "\$name" checkout -B main origin/main
    git -C "\$name" reset --hard origin/main
    git -C "\$name" clean -fdx -e .venv/
  else
    echo "Cloning \$name"
    GIT_SSH_COMMAND="\$git_ssh_command" git clone --progress --depth 1 --branch main "\$url" "\$name"
  fi
}

cleanup_stale_deploy_state
clone_or_update robot-bridge "${robot_bridge_repo}"
clone_or_update sdk_robot "${sdk_robot_repo}"

echo "Installing system packages"
printf '${sudo_password}\\n' | sudo -S -p '' env DEBIAN_FRONTEND=noninteractive apt-get update
printf '${sudo_password}\\n' | sudo -S -p '' env DEBIAN_FRONTEND=noninteractive apt-get install -y python3.12-venv curl tmux

echo "Creating sdk_robot virtualenv"
cd "\$HOME/Projects/sdk_robot"
python3 -m venv .venv --prompt sdk_robot

echo "Installing sdk_robot wheel"
wheel_path="/tmp/x2robot-1.0.9-py3-none-any.whl"
curl -L ${curl_proxy_args} -o "\$wheel_path" "${sdk_wheel_url}"
".venv/bin/python" -m pip install -i "${pip_index_url}" --upgrade pip
".venv/bin/python" -m pip install -i "${pip_index_url}" "\$wheel_path"

echo "Installing robot-bridge into sdk_robot virtualenv"
cd "\$HOME/Projects/robot-bridge"
"\$HOME/Projects/sdk_robot/.venv/bin/python" -m pip install \
  -i "${pip_index_url}" -e .

touch "\$HOME/.robot_bridge_env.sh"
grep -qxF 'source ~/.robot_bridge_env.sh' "\$HOME/.bashrc" 2>/dev/null || echo 'source ~/.robot_bridge_env.sh' >> "\$HOME/.bashrc"
grep -qxF 'source ~/.robot_bridge_env.sh' "\$HOME/.profile" 2>/dev/null || echo 'source ~/.robot_bridge_env.sh' >> "\$HOME/.profile"

python3 - <<'PY'
from pathlib import Path

env_path = Path.home() / ".robot_bridge_env.sh"
updates = {
    "RB_REPO": "\$HOME/Projects/robot-bridge",
    "RB_ROBOT_PORT": "${master_port}",
    "RB_PY": "\$HOME/Projects/sdk_robot/.venv/bin/python",
    "RB_X1PRO_MASTER_SDK_URL": "${sdk_url}",
}
# 本机统一用 RB_PY；旧的角色变量清掉，避免残留值覆盖 RB_PY
legacy = {"RB_ROBOT_PY", "RB_MASTER_PY", "RB_SCHEDULER_PY", "RB_POLICY_PY"}

lines = env_path.read_text().splitlines() if env_path.exists() else []
kept = []
for line in lines:
    stripped = line.strip()
    if not stripped.startswith("export "):
        kept.append(line)
        continue
    name = stripped[len("export "):].split("=", 1)[0].strip()
    if name not in updates and name not in legacy:
        kept.append(line)

for name, value in updates.items():
    kept.append(f"export {name}={value}")

env_path.write_text("\\n".join(kept).rstrip() + "\\n")
PY

echo
echo "Deployment finished."
echo "Repos:"
du -sh "\$HOME/Projects/robot-bridge" "\$HOME/Projects/sdk_robot" 2>/dev/null || true
echo
echo "Environment:"
grep '^export RB_' "\$HOME/.robot_bridge_env.sh" || true
EOF
)

echo "Deploying on ${host}"
ssh -A -T "${host}" "bash -se" <<< "${remote_script}"

if [[ -n "${proxy}" ]]; then
  echo "Closing temporary reverse SOCKS tunnel"
fi

# The launcher (web page for non-programmers: ssh authorization, the two
# site settings, one-click start) is autostarted on the master machine.
# Installing it needs no network, so it runs after the tunnel is gone.
# It refuses on a machine with a conflicting autostart entry — that stops
# this script too, on purpose.
echo
bash "$(dirname "$0")/launcher.sh" "${host}"
