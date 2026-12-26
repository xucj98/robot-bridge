"""Start a policy process and run a scheduler against a live simulation on the owning thread."""

import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "127.0.0.1"


def _port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def start_policy(config, *, device, log):
    """Return the child process and its URL. A separate Python environment can host the backend."""
    port = _port()
    python = Path(config.get("python", sys.executable)).expanduser()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    if config["backend"] == "openpi":
        env.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_ALLOCATOR="platform")
    child = subprocess.Popen(
        [python, "-u", "-m", "robot_bridge.evaluation", str(port), json.dumps(config)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    return child, f"ws://{HOST}:{port}"


def run_scheduler(env, policy_url, *, physics_dt, on_result, batch_size, execution, takeover, capture=None, record=None):
    """Run both services over WebSocket. Only the calling thread touches env or publishes results."""
    from robot_bridge.robot.server import create_controller, create_robot_server
    from robot_bridge.scheduler.openpi_batch import OpenPiBatchScheduler

    params = {"env": env, "physics_dt": physics_dt, "on_result": on_result, "record": record}
    controller = create_controller({"controller": "table1000", "params": params})
    port = _port()
    server = create_robot_server(controller, HOST, port)

    def run():
        try:
            scheduler = OpenPiBatchScheduler(
                policy_url,
                f"ws://{HOST}:{port}",
                control_hz=env.control_hz,
                batch_size=batch_size,
                after_sim_seconds=None if takeover is None else takeover["after_sim_seconds"],
                **execution,
            )
            return scheduler.run_batch(capture=capture, record=record)
        finally:
            server.shutdown()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch-scheduler") as executor:
        outcome = executor.submit(run)
        try:
            server.serve_forever()
        finally:
            server.shutdown()
        return outcome.result()


if __name__ == "__main__":
    from robot_bridge.policy.server import create_policy_server_from_config

    create_policy_server_from_config(json.loads(sys.argv[2]), host=HOST, port=int(sys.argv[1])).serve_forever()
