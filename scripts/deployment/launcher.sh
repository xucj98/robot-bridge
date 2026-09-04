#!/usr/bin/env bash
# launcher.sh — 在管理机上装启动器并设为开机自启（幂等，可重复跑）。
#
# 只装启动器与自启，不装仓库/venv/SDK；管理机可以是任意一台已部署机器。
#
# 重装不影响正在跑的服务：master/robot/scheduler 在各自的 tmux 会话里，
# 不在这个 unit 的 control group 里。
#
# 详见 docs/design/launcher.md §7。
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/deployment/launcher.sh [选项] <launcher-ssh>

  （无选项）        装/升级启动器 + 开机自启
  --check           只体检，不改动
  --force           明知有冲突自启，仍然继续装
  --uninstall       停用并移除自启（不动设置、仓库、密钥、tmux 会话）
  --port <n>        启动器端口（默认 8200；只有指定时才写进环境变量文件）

Example:
  bash scripts/deployment/launcher.sh jx-x1pro-m-369
  bash scripts/deployment/launcher.sh --check jx-x1pro-m-369
EOF
}

mode="install"
force=""
port=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)     mode="check";     shift ;;
    --uninstall) mode="uninstall"; shift ;;
    --force)     force="1";        shift ;;
    --port)      port="${2:-}";    shift 2 ;;
    -h|--help)   usage; exit 0 ;;
    -*)          echo "未知选项：$1" >&2; usage; exit 2 ;;
    *)           break ;;
  esac
done

if [[ $# -ne 1 ]]; then
  usage
  exit 2
fi

host="$1"
unit="rb-launcher.service"
sudo_password="123"
script_dir="$(cd "$(dirname "$0")" && pwd)"

# systemctl --user 经非交互 ssh 执行时可能拿不到 session bus，
# 否则会以一句莫名的 "Failed to connect to bus" 失败。
bus_preamble='
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
'

# `ssh host "bash -se"` is non-login and doesn't reliably source .profile.
# Load the topology file explicitly so non-default RB_REPO/RB_PY paths work.
env_preamble='
if [[ -r "$HOME/.robot_bridge_env.sh" ]]; then
  source "$HOME/.robot_bridge_env.sh"
fi
'

remote() { ssh -T "${host}" "bash -se" <<< "$1"; }

# ----------------------------------------------------------------------
# 卸载
# ----------------------------------------------------------------------
if [[ "${mode}" == "uninstall" ]]; then
  echo "在 ${host} 上停用启动器"
  remote "
set -uo pipefail
${bus_preamble}
systemctl --user disable --now ${unit} 2>/dev/null || true
rm -f \"\$HOME/.config/systemd/user/${unit}\"
systemctl --user daemon-reload 2>/dev/null || true
echo '已移除 ${unit}（设置文件、仓库、密钥、tmux 会话都没动）'
"
  exit 0
fi

# ----------------------------------------------------------------------
# 1. 体检
# ----------------------------------------------------------------------
echo "== 体检 ${host} =="
set +e
remote "
set -uo pipefail
${env_preamble}
cd \"\${RB_REPO:-\$HOME/Projects/robot-bridge}\" 2>/dev/null || {
  echo '✗ 没找到 robot-bridge 仓库'
  echo '    处理：先在启动器所在机器部署 robot-bridge'
  exit 1
}
exec \"\${RB_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python}\" \
    -m robot_bridge.launcher.preflight --repo "\$PWD" ${port:+--port ${port}}
"
preflight_code=$?
set -e

case "${preflight_code}" in
  0)  ;;
  1)  echo; echo "前置条件不满足，先按上面的提示处理。"; exit 1 ;;
  11) if [[ -z "${force}" ]]; then
        echo
        echo "这台机器上有会和启动器打架的自启项（见上）。"
        echo "确认后手工删掉再来，或者用 --force 强行继续（不会替你删任何东西）。"
        exit 11
      fi
      echo; echo "--force：已知有冲突，继续装。" ;;
  *)  echo "体检失败（退出码 ${preflight_code}）"; exit "${preflight_code}" ;;
esac

if [[ "${mode}" == "check" ]]; then
  echo; echo "只体检，未改动任何东西。"
  exit 0
fi

# ----------------------------------------------------------------------
# 2-6. 装
# ----------------------------------------------------------------------
echo
echo "== 安装 =="
unit_body="$(cat "${script_dir}/${unit}")"

remote "
set -euo pipefail
${env_preamble}
${bus_preamble}
cd \"\${RB_REPO:-\$HOME/Projects/robot-bridge}\"
RB_PY_BIN=\"\${RB_PY:-\$HOME/Projects/sdk_robot/.venv/bin/python}\"

# 2. 准备启动器专用密钥；本机授权用于任一目标配置为本机的场景
\"\$RB_PY_BIN\" - <<'PY'
from robot_bridge.launcher import ssh
ssh.ensure_key()
ssh.authorize_local()
print('密钥就绪：~/.ssh/id_rb_launcher（已授权本机）')
PY

# 3. unit
mkdir -p \"\$HOME/.config/systemd/user\"
cat > \"\$HOME/.config/systemd/user/${unit}\" <<'UNIT'
${unit_body}
UNIT

$(if [[ -n "${port}" ]]; then
  printf '%s\n' "\"\$RB_PY_BIN\" - <<'PY'
from pathlib import Path
path = Path.home() / '.robot_bridge_env.sh'
lines = [l for l in path.read_text().splitlines()
         if not l.strip().startswith('export RB_LAUNCHER_PORT=')]
lines.append('export RB_LAUNCHER_PORT=${port}')
path.write_text('\\\\n'.join(lines).rstrip() + '\\\\n')
print('已写入 RB_LAUNCHER_PORT=${port}')
PY"
fi)

# 4-6. daemon-reload → linger → enable + restart
systemctl --user daemon-reload
loginctl enable-linger \"\$USER\" 2>/dev/null \
  || printf '%s\n' '${sudo_password}' | sudo -S -p '' loginctl enable-linger \"\$USER\"
systemctl --user enable ${unit}
# 用 restart 而不是 enable --now：对已在跑的旧 unit，--now 不会重读新的 ExecStart
systemctl --user restart ${unit}
echo '已启用并重启 ${unit}'
"

# ----------------------------------------------------------------------
# 7. 验证
# ----------------------------------------------------------------------
echo
echo "== 验证 =="
remote "
set -uo pipefail
${env_preamble}
${bus_preamble}
fail=0
port=\${RB_LAUNCHER_PORT:-${port:-8200}}

state=\$(systemctl --user is-enabled ${unit} 2>&1 || true)
[[ \"\$state\" == enabled ]] && echo \"✓ 开机自启已启用\" \
  || { echo \"✗ unit 未启用（is-enabled=\$state）\"; fail=1; }

linger=\$(loginctl show-user \"\$USER\" -p Linger 2>&1 || true)
[[ \"\$linger\" == *Linger=yes* ]] && echo \"✓ linger 已开（无人登录也会启动）\" \
  || { echo \"✗ linger 未开（\$linger）—— 注销后启动器会被杀\"; fail=1; }

for _ in \$(seq 1 20); do
  curl -sf -m 5 \"http://127.0.0.1:\$port/\" 2>/dev/null | grep -q '<title' && break
  sleep 1
done
if curl -sf -m 5 \"http://127.0.0.1:\$port/\" 2>/dev/null | grep -q '<title'; then
  echo \"✓ 页面可以打开（:\$port）\"
else
  echo \"✗ 页面打不开（:\$port）\"
  systemctl --user status ${unit} --no-pager -n 20 2>&1 | sed 's/^/    /'
  fail=1
fi

echo
systemctl --user status ${unit} --no-pager -n 3 2>&1 | head -4 | sed 's/^/    /'
exit \$fail
"

ip=$(ssh -T "${host}" "hostname -I 2>/dev/null | awk '{print \$1}'" || true)
echo
echo "完成。页面：http://${ip:-<${host}的IP>}:${port:-8200}/"
echo "下一步：在页面上分别填写主臂机、从臂机、调度机 SSH 地址并测试/授权。"
