import os
import subprocess
import sys
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "launch" / "control_center.sh"


def test_control_center_help_has_no_runtime_side_effects():
    result = subprocess.run(
        ["bash", str(SCRIPT), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "start|stop|restart|status|logs|open" in result.stdout


def test_control_center_is_executable():
    assert SCRIPT.stat().st_mode & 0o111


def test_policy_manager_unit_uses_configured_repo_path():
    unit = (REPO_ROOT / "scripts" / "deployment" /
            "rb-policy-manager.service").read_text(encoding="utf-8")

    assert 'cd "${RB_REPO:-$HOME/Projects/robot-bridge}"' in unit
    assert "WorkingDirectory=%h/Projects/robot-bridge" not in unit


def test_launcher_page_is_the_three_ui_landing_page():
    page = (REPO_ROOT / "robot_bridge" / "launcher" / "static" /
            "launcher.html").read_text(encoding="utf-8")

    assert '<title>机器人控制中心</title>' in page
    assert 'id="portal-manager"' in page
    assert 'id="portal-control"' in page
    assert 'id="portal-launcher-state"' in page
    assert "isLoopback(policyHost)" in page


def _executable(path: Path, body: str) -> None:
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    path.chmod(0o755)


def test_start_is_idempotent_and_starts_manager_before_launcher(tmp_path):
    fake_bin = tmp_path / "bin"
    state_dir = tmp_path / "state"
    fake_bin.mkdir()
    state_dir.mkdir()
    log = tmp_path / "systemctl.log"

    _executable(fake_bin / "systemctl", r"""
        #!/usr/bin/env bash
        [[ "${1:-}" == "--user" ]] && shift
        cmd="${1:-}"; shift || true
        printf '%s %s\n' "$cmd" "$*" >> "$FAKE_SYSTEMCTL_LOG"
        case "$cmd" in
          is-active)
            [[ "${1:-}" == "--quiet" ]] && shift
            [[ -f "$FAKE_STATE_DIR/${1}.active" ]]
            ;;
          start|restart)
            for arg in "$@"; do
              [[ "$arg" == *.service ]] && touch "$FAKE_STATE_DIR/$arg.active"
            done
            ;;
          stop)
            for arg in "$@"; do rm -f "$FAKE_STATE_DIR/$arg.active"; done
            ;;
          daemon-reload|enable|status) exit 0 ;;
          *) exit 0 ;;
        esac
    """)
    _executable(fake_bin / "curl", "#!/usr/bin/env bash\nexit 0\n")
    _executable(fake_bin / "ss", "#!/usr/bin/env bash\nexit 0\n")
    _executable(fake_bin / "tmux", "#!/usr/bin/env bash\nexit 1\n")
    _executable(fake_bin / "loginctl", "#!/usr/bin/env bash\nexit 0\n")
    _executable(fake_bin / "hostname", "#!/usr/bin/env bash\necho 192.0.2.10\n")

    env = os.environ.copy()
    env.update({
        "HOME": str(tmp_path),
        "RB_ENV_FILE": str(tmp_path / "missing-env"),
        "RB_REPO": str(REPO_ROOT),
        "RB_PY": sys.executable,
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "FAKE_SYSTEMCTL_LOG": str(log),
        "FAKE_STATE_DIR": str(state_dir),
    })
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)

    first = subprocess.run(
        ["bash", str(SCRIPT), "start"], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, check=False,
    )
    second = subprocess.run(
        ["bash", str(SCRIPT), "start"], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True, check=False,
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert "http://192.0.2.10:8200/" in first.stdout
    calls = log.read_text(encoding="utf-8").splitlines()
    assert calls.index("start rb-policy-manager.service") \
        < calls.index("start rb-launcher.service")
    assert (tmp_path / ".config/systemd/user/rb-policy-manager.service").is_file()
    assert (tmp_path / ".config/systemd/user/rb-launcher.service").is_file()
