import subprocess

import pytest

from robot_bridge.launcher import robot_pose
from robot_bridge.robot.x1pro_pose import validate_pose


def test_apply_remote_runs_validated_script_and_parses_result(monkeypatch, tmp_path):
    seen = {}

    def fake_run(target, remote, home=None, timeout=None):
        seen.update(target=target, remote=remote, home=home, timeout=timeout)
        return subprocess.CompletedProcess(
            [], 0, '{"target": {}, "current": {"lift": 0.5}}\n', ""
        )

    monkeypatch.setattr(robot_pose.ssh_mod, "run", fake_run)
    result = robot_pose.apply_remote(validate_pose(0.5, -0.2, 0.3), "lm-x1pro",
                                     home=tmp_path)
    assert result["current"]["lift"] == 0.5
    assert seen["target"] == "lm-x1pro" and seen["home"] == tmp_path
    assert "scripts/set_x1pro_robot_pose.py" in seen["remote"]
    assert "--lift 0.5" in seen["remote"]


def test_apply_remote_reports_remote_failure(monkeypatch):
    monkeypatch.setattr(
        robot_pose.ssh_mod, "run",
        lambda *a, **k: subprocess.CompletedProcess([], 1, "", "SDK refused\n"),
    )
    with pytest.raises(RuntimeError, match="SDK refused"):
        robot_pose.apply_remote(validate_pose(0.4, 0, 0.3), "lm-x1pro")
