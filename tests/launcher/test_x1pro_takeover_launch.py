"""CPU-only contract tests for the x1pro takeover shell entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.launcher.conftest import REPO_ROOT

SCRIPT = Path(REPO_ROOT) / "scripts" / "launch" / "x1pro_takeover.sh"


@pytest.fixture
def fake_tmux_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run pane commands locally while replacing tmux, sleep, and ssh.

    This covers the shell wiring without creating a tmux session, contacting a
    machine, or starting a policy process.  The fake tmux executes each typed
    pane command synchronously, so the fake ssh log proves which remote entry
    points the launch script actually selected.
    """

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tmux_log = tmp_path / "tmux.jsonl"
    ssh_log = tmp_path / "ssh.jsonl"

    (bin_dir / "tmux").write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json
            import os
            import subprocess
            import sys

            args = sys.argv[1:]
            entry = {{"args": args, "policy_url": os.environ.get("RB_POLICY_URL")}}
            if args and args[0] == "send-keys":
                entry["command"] = args[-2]
            with open({str(tmux_log)!r}, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\\n")
            if args and args[0] == "split-window":
                print("%fake-pane")
            if args and args[0] == "send-keys":
                pane_env = os.environ.copy()
                stale_policy_url = os.environ.get("FAKE_TMUX_PANE_POLICY_URL")
                if stale_policy_url is not None:
                    pane_env["RB_POLICY_URL"] = stale_policy_url
                raise SystemExit(subprocess.run(["bash", "-c", args[-2]], env=pane_env).returncode)
            """
        )
    )
    (bin_dir / "ssh").write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json
            import sys
            with open({str(ssh_log)!r}, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(sys.argv[1:]) + "\\n")
            """
        )
    )
    (bin_dir / "sleep").write_text("#!/bin/sh\nexit 0\n")
    for command in bin_dir.iterdir():
        command.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return tmux_log, ssh_log


def _environment(**overrides: str) -> dict[str, str]:
    env = dict(os.environ)
    for name in (
        "RB_OPENPI_POLICY_CONFIG",
        "RB_OPENPI_POLICY_DIR",
        "RB_POLICY_PORT",
        "RB_POLICY_SSH",
        "RB_POLICY_URL",
        "RB_ROBOT_SSH",
        "RB_ROBOT_URL",
        "RB_MASTER_SSH",
        "RB_MASTER_URL",
        "RB_SCHEDULER_SSH",
        "FAKE_TMUX_PANE_POLICY_URL",
    ):
        env.pop(name, None)
    env.update(
        {
            "RB_ROBOT_SSH": "robot@test.invalid",
            "RB_ROBOT_URL": "ws://robot.test.invalid:9946",
            "RB_MASTER_SSH": "master@test.invalid",
            "RB_MASTER_URL": "ws://master.test.invalid:9948",
            "RB_SCHEDULER_SSH": "scheduler@test.invalid",
        }
    )
    env.update(overrides)
    return env


def _run(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


def _records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_skip_policy_uses_selected_pm_url_without_starting_policy(
    fake_tmux_ssh: tuple[Path, Path],
) -> None:
    tmux_log, ssh_log = fake_tmux_ssh
    selected_url = "ws://policy-manager.test.invalid:8953"
    proc = _run(
        "--skip-policy",
        env=_environment(
            RB_POLICY_URL=selected_url,
            RB_POLICY_PORT="8949",
            FAKE_TMUX_PANE_POLICY_URL="ws://stale-manager.test.invalid:8949",
        ),
    )

    assert proc.returncode == 0, proc.stderr
    pane_commands = [record.get("command", "") for record in _records(tmux_log)]
    assert any("--skip-policy: using an already-ready external Policy Manager policy" in command
               for command in pane_commands)
    assert all("run_policy_server.sh" not in command for command in pane_commands)

    scheduler_command = next(command for command in pane_commands if "run_scheduler.sh" in command)
    assert f"RB_POLICY_URL={selected_url}" in scheduler_command
    assert "8949" not in scheduler_command

    ssh_calls = _records(ssh_log)
    assert len(ssh_calls) == 3
    assert not any("policy@test.invalid" in call for call in ssh_calls)
    scheduler_call = next(call for call in ssh_calls if any("run_scheduler.py" in part for part in call))
    assert any(f"--policy-url {selected_url}" in part for part in scheduler_call)
    assert not any("8949" in part for part in scheduler_call)


def test_default_path_still_starts_the_manual_policy(
    fake_tmux_ssh: tuple[Path, Path],
) -> None:
    tmux_log, ssh_log = fake_tmux_ssh
    proc = _run(
        env=_environment(
            RB_OPENPI_POLICY_DIR="/checkpoint/manual",
            RB_POLICY_SSH="policy@test.invalid",
            RB_POLICY_URL="ws://manual-policy.test.invalid:8946",
        )
    )

    assert proc.returncode == 0, proc.stderr
    pane_commands = [record.get("command", "") for record in _records(tmux_log)]
    assert any(command.endswith("scripts/remote_server/run_policy_server.sh") for command in pane_commands)
    assert not any("--skip-policy: using an already-ready" in command for command in pane_commands)
    ssh_calls = _records(ssh_log)
    assert len(ssh_calls) == 4
    assert any("policy@test.invalid" in call for call in ssh_calls)


@pytest.mark.parametrize("url", [None, "http://policy.test.invalid:8953", "ws://policy bad"])
def test_skip_policy_rejects_missing_or_invalid_url(url: str | None) -> None:
    env = _environment()
    if url is not None:
        env["RB_POLICY_URL"] = url

    proc = _run("--skip-policy", env=env)

    assert proc.returncode == 2
    assert "--skip-policy requires a nonempty ws:// or wss:// RB_POLICY_URL" in proc.stderr


def test_help_and_unknown_option_do_not_start_a_session() -> None:
    help_proc = _run("--help", env=_environment())
    assert help_proc.returncode == 0
    assert "--skip-policy" in help_proc.stdout

    unknown_proc = _run("--unexpected", env=_environment())
    assert unknown_proc.returncode == 2
    assert "Unknown option: --unexpected" in unknown_proc.stderr
