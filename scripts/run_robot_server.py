#!/usr/bin/env python3
"""Start the robot server. 

Controller-specific env vars are declared in the config yaml's env_map; 
UDP port = TCP port + 1.

Usage:
    python scripts/run_robot_server.py --config configs/robot_controllers/x1pro.yaml
"""

import argparse
import atexit
import logging
import os
import signal

from robot_bridge.config import load_config, apply_overrides
from robot_bridge.utils.logging import configure_logging
from robot_bridge.robot.server import create_robot_server_from_config


def _env_int(name, default=None):
    v = os.environ.get(name)
    return int(v) if v is not None else default


def main():
    p = argparse.ArgumentParser(description="Robot server")
    p.add_argument("--config", required=True, help="Path to controller config YAML")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=_env_int("RB_ROBOT_PORT", 9000))
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    configure_logging()

    config = load_config(args.config)
    env_map = config.pop("env_map", {})
    config = apply_overrides(config, overrides=args.overrides, env_map=env_map)

    udp_port = args.port + 1

    log = logging.getLogger(__name__)

    # Register signal handlers and atexit early so cleanup fires
    # even when initialization (create_robot_server_from_config) fails
    # mid-way — e.g. stream_worker crashes during SDK setup.
    server = None
    _shutdown_done = False

    def _do_shutdown():
        nonlocal _shutdown_done
        if _shutdown_done:
            return
        _shutdown_done = True
        if server is not None:
            log.info("Shutting down robot server (port %d) …", args.port)
            try:
                server.shutdown()
            except Exception:
                log.exception("Error during shutdown")
            log.info("Robot server shut down (port %d released).", args.port)

    def _signal_handler(signum, frame):
        log.info("Received signal %s, initiating shutdown …", signum)
        # Switch to default handler so a second Ctrl+C during shutdown
        # (e.g. during the ~6s homing sequence) kills the process
        # immediately instead of being ignored.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if signum == signal.SIGINT:
            log.warning("Homing in progress — press Ctrl+C again to force-exit")
        _do_shutdown()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    atexit.register(_do_shutdown)

    log.info(
        "Robot server starting (controller=%s, tcp=%d, udp=%d)",
        config["controller"], args.port, udp_port,
    )

    server = create_robot_server_from_config(config, host=args.host, port=args.port, udp_port=udp_port)

    try:
        server.serve_forever()
    finally:
        _do_shutdown()


if __name__ == "__main__":
    main()
