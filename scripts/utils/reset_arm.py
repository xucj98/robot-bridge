#!/usr/bin/env python3
"""Reset X1Pro arms by calling the robot server homing command."""

import argparse
import os
import sys

from robot_bridge.transport.websocket import WebSocketClient


def main() -> int:
    parser = argparse.ArgumentParser(description="Call robot server homing/reset-arm command.")
    parser.add_argument(
        "--robot-url",
        default=os.environ.get("RB_ROBOT_URL", "ws://127.0.0.1:9946"),
        help="Robot server WebSocket URL. Defaults to RB_ROBOT_URL or ws://127.0.0.1:9946.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="WebSocket connect/response timeout in seconds.",
    )
    args = parser.parse_args()

    print(f"Connecting to {args.robot_url} ...", flush=True)
    client = WebSocketClient(url=args.robot_url, timeout=args.timeout)
    try:
        print("Calling homing/reset_arm ...", flush=True)
        resp = client.call({"cmd": "homing"})
    finally:
        client.close()

    if resp.get("status") != "ok":
        print(f"reset_arm failed: {resp}", file=sys.stderr)
        return 1

    print(f"reset_arm ok: {resp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
