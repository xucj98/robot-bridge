"""Public scheduler-entry registration stays lazy and preserves old paths."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from scripts import run_scheduler


@pytest.mark.parametrize(
    ("scheduler_name", "module_path", "class_name", "expects_master"),
    [
        ("openpi", "robot_bridge.scheduler.openpi", "OpenPiScheduler", False),
        ("openpi_offline", "robot_bridge.scheduler.openpi_offline", "OpenPiOfflineScheduler", False),
        ("openpi_takeover", "robot_bridge.scheduler.openpi_takeover", "OpenPiTakeoverScheduler", True),
        ("openpi_simulation", "robot_bridge.scheduler.openpi_simulation", "OpenPiSimulationScheduler", False),
        ("dm05_simulation", "robot_bridge.scheduler.dm05", "DM05SimulationScheduler", False),
        ("mem0_simulation", "robot_bridge.scheduler.mem0", "Mem0SimulationScheduler", False),
    ],
)
def test_scheduler_entry_selects_registered_class(
    monkeypatch, tmp_path, scheduler_name, module_path, class_name, expects_master
):
    scheduler = Mock()
    backend_module = ModuleType(module_path)
    setattr(backend_module, class_name, scheduler)
    monkeypatch.setitem(sys.modules, module_path, backend_module)

    config = tmp_path / "scheduler.yaml"
    config.write_text(f"scheduler: {scheduler_name}\nparams:\n  marker: kept\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_scheduler.py",
            "--config",
            str(config),
            "--policy-url",
            "ws://policy.test:8946",
            "--robot-url",
            "ws://robot.test:9946",
            "--master-url",
            "ws://master.test:9948",
        ],
    )

    monkeypatch.setattr(run_scheduler, "configure_logging", lambda: None)
    run_scheduler.main()

    expected = {
        "policy_url": "ws://policy.test:8946",
        "robot_url": "ws://robot.test:9946",
        "marker": "kept",
        "control_port": None,
        "cli_overrides": frozenset(),
    }
    if expects_master:
        expected["master_url"] = "ws://master.test:9948"
    scheduler.assert_called_once_with(**expected)
    scheduler.return_value.run.assert_called_once_with()
