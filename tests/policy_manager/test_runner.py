"""Instance lifecycle and registry, using the mock backend (starts in ~1s)."""

import os
import signal
import socket
import sys
import time
from pathlib import Path

import pytest

from robot_bridge.policy_manager.backends import BackendSpec
from robot_bridge.policy_manager.gpus import GpuInventory, parse_query
from robot_bridge.policy_manager.runner import InstanceRegistry, PortInUse

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_PORT = 18930
STEP = Path("/unused/step")


@pytest.fixture
def spec():
    return BackendSpec(name="mock", config="configs/policy_backends/mock.yaml",
                       ckpt_root=Path("/unused"),
                       gpu_memory_env="XLA_PYTHON_CLIENT_MEM_FRACTION")


@pytest.fixture
def registry(tmp_path):
    reg = InstanceRegistry(
        REPO_ROOT, python_exe=sys.executable, port_base=BASE_PORT, default_gpu="",
        probe_timeout_s=30.0, probe_interval_s=0.3, sigint_grace_s=8.0,
        log_dir=tmp_path / "logs",
    )
    yield reg
    reg.shutdown()


def wait_state(registry, port, states, timeout=40.0):
    deadline = time.monotonic() + timeout
    while True:
        st = next((i for i in registry.statuses() if i["port"] == port), None)
        assert st is not None, f"instance :{port} vanished"
        if st["state"] in states:
            return st
        assert time.monotonic() < deadline, f"stuck in {st['state']} ({st['error']})"
        time.sleep(0.1)


def test_two_instances_side_by_side(registry, spec):
    a = registry.deploy(spec, "h", "g/r/1", STEP)
    b = registry.deploy(spec, "h", "g/r/2", STEP)
    assert (a.port, b.port) == (BASE_PORT, BASE_PORT + 1)   # lowest free upward

    for port in (a.port, b.port):
        st = wait_state(registry, port, ("running", "error"))
        assert st["state"] == "running", st["error"]

    # independent logs, no interleaving
    log_a = registry.get(a.port).get_log()
    log_b = registry.get(b.port).get_log()
    assert any(f"port={a.port}" in line for line in log_a)
    assert not any(f"port={b.port}" in line for line in log_a)
    assert any(f"port={b.port}" in line for line in log_b)

    # one crash leaves the other untouched
    os.kill(next(i["pid"] for i in registry.statuses() if i["port"] == a.port),
            signal.SIGKILL)
    st_a = wait_state(registry, a.port, ("error",), timeout=15)
    assert "exited" in st_a["error"]
    st_b = next(i for i in registry.statuses() if i["port"] == b.port)
    assert st_b["state"] == "running"

    # error entry keeps its port: allocation skips it
    c = registry.deploy(spec, "h", "g/r/3", STEP)
    assert c.port == BASE_PORT + 2

    # stopping removes the entry and frees the port for reuse
    registry.stop(b.port)
    assert all(i["port"] != b.port for i in registry.statuses())
    d = registry.deploy(spec, "h", "g/r/4", STEP)
    assert d.port == b.port


def test_ports_of_and_stop(registry, spec):
    a = registry.deploy(spec, "h", "g/r/1", STEP)
    wait_state(registry, a.port, ("running", "error"))
    b = registry.deploy(spec, "h", "g/r/1", STEP)       # same model twice = allowed
    wait_state(registry, b.port, ("running", "error"))
    assert registry.ports_of("mock", "h", "g/r/1") == [a.port, b.port]
    registry.stop(a.port)
    assert registry.ports_of("mock", "h", "g/r/1") == [b.port]
    with pytest.raises(KeyError):
        registry.stop(a.port)


def test_port_in_use_by_instance(registry, spec):
    a = registry.deploy(spec, "h", "g/r/1", STEP)
    wait_state(registry, a.port, ("running", "error"))
    with pytest.raises(PortInUse) as exc:
        registry.deploy(spec, "h", "g/r/2", STEP, port=a.port)
    assert exc.value.reason == "port_in_use_by_instance"
    assert exc.value.instance["path"] == "g/r/1"

    # replace=true: same port, new model
    b = registry.deploy(spec, "h", "g/r/2", STEP, port=a.port, replace=True)
    assert b.port == a.port
    st = wait_state(registry, a.port, ("running", "error"))
    assert st["state"] == "running" and st["path"] == "g/r/2"


def test_port_in_use_external(registry, spec):
    with socket.socket() as squatter:
        squatter.bind(("0.0.0.0", BASE_PORT + 7))
        squatter.listen(1)
        with pytest.raises(PortInUse) as exc:
            registry.deploy(spec, "h", "g/r/1", STEP, port=BASE_PORT + 7)
        assert exc.value.reason == "port_in_use_external"
        # auto-allocation skips the squatted port too
        inst = registry.deploy(spec, "h", "g/r/1", STEP)
        assert inst.port != BASE_PORT + 7


def test_memory_fraction_injection(registry, spec, monkeypatch, tmp_path):
    """GB → fraction lands in the child env only when the backend declares
    a mechanism and a value was given."""
    gpus = parse_query("0, NVIDIA GeForce RTX 4090, 24564, 0, 24564\n")
    monkeypatch.setattr("robot_bridge.policy_manager.gpus.query", lambda: gpus)
    registry._inventory = GpuInventory()

    inst = registry.deploy(spec, "h", "g/r/1", STEP, gpu="0", memory_gb=8)
    env = inst._env()
    assert env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.3335"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"

    # no memory given → variable absent
    inst2 = registry.deploy(spec, "h", "g/r/2", STEP, gpu="0")
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in inst2._env()

    # backend without the mechanism → never injected, even with a value
    torch_spec = BackendSpec(name="torchy", config=spec.config,
                             ckpt_root=Path("/unused"))
    inst3 = registry.deploy(torch_spec, "h", "g/r/3", STEP, gpu="0", memory_gb=8)
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in inst3._env()

    assert registry.suggested_gpu() == "0"


def test_probe_timeout_kills_child(tmp_path, spec):
    fake = tmp_path / "fake_python"
    fake.write_text("#!/bin/bash\nsleep 300\n")
    fake.chmod(0o755)
    reg = InstanceRegistry(REPO_ROOT, python_exe=str(fake), port_base=BASE_PORT + 20,
                           default_gpu="", probe_timeout_s=2.0, probe_interval_s=0.3,
                           sigint_grace_s=1.0, sigterm_grace_s=1.0,
                           log_dir=tmp_path / "logs")
    try:
        inst = reg.deploy(spec, "h", "g/r/1", STEP)
        st = wait_state(reg, inst.port, ("error",), timeout=20)
        assert "not ready" in st["error"] and st["pid"] is None
    finally:
        reg.shutdown()


def test_spawn_failure(tmp_path, spec):
    reg = InstanceRegistry(REPO_ROOT, python_exe="/nonexistent/python",
                           port_base=BASE_PORT + 30, default_gpu="",
                           log_dir=tmp_path / "logs")
    try:
        inst = reg.deploy(spec, "h", "g/r/1", STEP)
        st = wait_state(reg, inst.port, ("error",), timeout=10)
        assert "spawn failed" in st["error"]
    finally:
        reg.shutdown()
