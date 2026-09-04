import copy
import re
import shlex
import subprocess

import pytest
import yaml

from robot_bridge.robot.controllers.x1pro.gains import (
    ControllerGainError,
    ControllerGainFault,
    ControllerGainManager,
    scaled_gains,
    uniform_percent,
)

KP = [400.0, 400.0, 400.0, 66.0, 33.0, 30.0] * 2
KD = [20.0, 20.0, 20.0, 0.8, 0.8, 1.0] * 2


def config():
    return {
        "container": "test-container",
        "controller": "dual_arm_cartesian_controller",
        "controller_manager": "/controller_manager",
        "node": "/dual_arm_cartesian_controller",
        "baseline_stiffness": KP,
        "baseline_damping": KD,
        "min_percent": 50,
        "max_percent": 120,
        "steps_percent": [1, 5, 10],
    }


class FakeRunner:
    def __init__(self, kp=None, kd=None):
        self.params = {
            "/dual_arm_cartesian_controller": {
                "ros__parameters": {
                    "joint_stiffness": list(kp or scaled_gains(KP, 95)),
                    "joint_damping": list(kd or KD),
                    "unrelated_parameter": 123,
                    # ros2 param dump emits this typed empty string array as
                    # ``[]``; feeding it back makes rclcpp see NOT_SET.
                    "waist_joint_names": [],
                }
            }
        }
        self.files = {}
        self.state = "active"
        self.commands = []
        self.events = []
        self.fail_candidate_load = False
        self.fail_original_load = False

    def __call__(self, command, *, input=None, **kwargs):
        self.commands.append(command)
        if command[:3] == ["docker", "exec", "-i"]:
            path = re.search(r"cat > (\S+)$", command[-1]).group(1)
            self.files[shlex.split(path)[0]] = input
            return self._ok()
        if command[:3] == ["docker", "exec", "test-container"] and command[3:5] == ["rm", "-f"]:
            for path in command[5:]:
                self.files.pop(path, None)
            return self._ok()

        inner = command[-1]
        args = shlex.split(inner.split("exec ros2 ", 1)[1])
        if args[:3] == ["param", "dump", "/dual_arm_cartesian_controller"]:
            self.events.append("dump")
            return self._ok(yaml.safe_dump(self.params, sort_keys=False))
        if args[:3] == ["param", "set", "/controller_manager"]:
            assert args[3:] == ["dual_arm_cartesian_controller.params_file", "[]"]
            self.events.append("clear:param-file")
            return self._ok("Set parameter successful\n")
        if args[:2] == ["control", "list_controllers"]:
            self.events.append(f"state:{self.state}")
            text = "" if self.state == "unloaded" else (
                f"dual_arm_cartesian_controller  vendor/Controller  {self.state}\n"
            )
            return self._ok(text)
        if args[:3] == ["control", "set_controller_state", "dual_arm_cartesian_controller"]:
            if self.state == "unloaded":
                return self._fail("not loaded")
            self.state = args[3]
            self.events.append(f"set:{self.state}")
            return self._ok()
        if args[:3] == ["control", "unload_controller", "dual_arm_cartesian_controller"]:
            if self.state == "unloaded":
                return self._fail("not loaded")
            self.state = "unloaded"
            self.events.append("unload")
            return self._ok()
        if args[:3] == ["control", "load_controller", "dual_arm_cartesian_controller"]:
            path = args[3]
            if path.endswith("_candidate.yaml") and self.fail_candidate_load:
                return self._fail("candidate rejected")
            if path.endswith("_original.yaml") and self.fail_original_load:
                return self._fail("rollback rejected")
            self.params = yaml.safe_load(self.files[path])
            loaded_params = self.params["/dual_arm_cartesian_controller"]["ros__parameters"]
            if any(value is None or value == [] for value in loaded_params.values()):
                return self._fail("parameter_value_from failed: No parameter value set")
            self.state = "active"
            self.events.append(
                "load:original" if path.endswith("_original.yaml") else "load:candidate"
            )
            return self._ok()
        raise AssertionError(args)

    @staticmethod
    def _ok(stdout=""):
        return subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")

    @staticmethod
    def _fail(stderr):
        return subprocess.CompletedProcess([], 1, stdout="", stderr=stderr)


def test_percent_math_and_non_uniform_detection():
    assert uniform_percent(scaled_gains(KP, 95), KP) == 95
    assert scaled_gains(KP, 95)[3:6] == [62.7, 31.35, 28.5]
    within_tolerance = scaled_gains(KP, 95)
    within_tolerance[0] += KP[0] * 5e-7
    assert uniform_percent(within_tolerance, KP) == pytest.approx(95, abs=1e-4)
    custom = scaled_gains(KP, 95)
    custom[4] += 1
    assert uniform_percent(custom, KP) is None


def test_adjust_reloads_full_parameter_dump_and_verifies():
    runner = FakeRunner()
    manager = ControllerGainManager(config(), runner=runner)

    status = manager.adjust("kp", 5)

    assert status["percent"] == {"kp": 100, "kd": 100}
    assert status["controller_state"] == "active"
    assert runner.params["/dual_arm_cartesian_controller"]["ros__parameters"]["unrelated_parameter"] == 123
    assert "waist_joint_names" not in runner.params[
        "/dual_arm_cartesian_controller"
    ]["ros__parameters"]
    assert runner.events == [
        "dump", "state:active", "set:inactive", "unload", "load:candidate",
        "clear:param-file", "state:active", "dump", "clear:param-file",
    ]
    assert runner.files == {}


@pytest.mark.parametrize("delta", [0, 2, -7, 10.5, True, None])
def test_adjust_rejects_unknown_steps(delta):
    manager = ControllerGainManager(config(), runner=FakeRunner())
    with pytest.raises(ControllerGainError, match="delta_percent"):
        manager.adjust("kp", delta)


def test_adjust_rejects_bounds_and_custom_values_without_disruption():
    runner = FakeRunner(kp=scaled_gains(KP, 50))
    manager = ControllerGainManager(config(), runner=runner)
    with pytest.raises(ControllerGainError, match="outside"):
        manager.adjust("kp", -1)
    assert runner.state == "active"

    runner = FakeRunner(kp=scaled_gains(KP, 120))
    manager = ControllerGainManager(config(), runner=runner)
    with pytest.raises(ControllerGainError, match="outside"):
        manager.adjust("kp", 1)
    assert runner.state == "active"

    custom = scaled_gains(KP, 95)
    custom[0] += 1
    runner = FakeRunner(kp=custom)
    manager = ControllerGainManager(config(), runner=runner)
    with pytest.raises(ControllerGainError, match="not a uniform"):
        manager.adjust("kp", 1)
    assert runner.state == "active"


@pytest.mark.parametrize(("start", "delta", "target"), [(51, -1, 50), (110, 10, 120)])
def test_adjust_accepts_exact_range_boundaries(start, delta, target):
    runner = FakeRunner(kp=scaled_gains(KP, start))
    manager = ControllerGainManager(config(), runner=runner)

    status = manager.adjust("kp", delta)

    assert status["percent"]["kp"] == target
    assert status["current"]["kp"] == scaled_gains(KP, target)


def test_candidate_failure_rolls_back_original_and_cleans_files():
    runner = FakeRunner()
    before = copy.deepcopy(runner.params)
    runner.fail_candidate_load = True
    manager = ControllerGainManager(config(), runner=runner)

    with pytest.raises(ControllerGainError, match="original gains restored"):
        manager.adjust("kp", 1)

    assert runner.state == "active"
    restored = runner.params["/dual_arm_cartesian_controller"]["ros__parameters"]
    expected = before["/dual_arm_cartesian_controller"]["ros__parameters"]
    assert restored["joint_stiffness"] == expected["joint_stiffness"]
    assert restored["joint_damping"] == expected["joint_damping"]
    assert restored["unrelated_parameter"] == expected["unrelated_parameter"]
    assert "waist_joint_names" not in restored
    assert manager.fault is None
    assert runner.files == {}


def test_rollback_failure_sets_persistent_fault():
    runner = FakeRunner()
    runner.fail_candidate_load = True
    runner.fail_original_load = True
    manager = ControllerGainManager(config(), runner=runner)

    with pytest.raises(ControllerGainFault, match="rollback also failed"):
        manager.adjust("kp", 1)

    assert manager.fault
    assert manager.status()["controller_state"] == "fault"
    with pytest.raises(ControllerGainFault):
        manager.reset()
    assert runner.files == {}


def test_reset_accepts_custom_values_and_restores_both_factory_arrays():
    custom_kp = list(KP)
    custom_kp[0] = 333
    runner = FakeRunner(kp=custom_kp, kd=scaled_gains(KD, 80))
    manager = ControllerGainManager(config(), runner=runner)

    status = manager.reset()

    assert status["percent"] == {"kp": 100, "kd": 100}
    assert status["current"] == {"kp": KP, "kd": KD}
