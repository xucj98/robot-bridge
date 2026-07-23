#!/usr/bin/env python3
"""Probe mech-arm SDK execution lag — no VR needed.

Commands a small sinusoidal offset on one arm's end-effector position via
the robot server (UDP execute), and reads back the actual end-pose
(WebSocket get_obs) at the same rate.  The lag between the commanded
target sinusoid and the actual sinusoid (cross-correlation) = the mech-arm
SDK / firmware execution delay downstream of the robot-bridge transport.

The teleop->exec link is already shown ~2ms by the timing logs, so any lag
measured here is the SDK/firmware smoothing (or the delay-estimator
buffer_delay, which is known and subtracted).

Safety: small amplitude (default 3cm), Ctrl+C aborts and returns to base.
Keep hands clear of the arm while running.

Usage:
    .venv/bin/python -m robot_bridge.scripts.latency_probe --side right
"""
import argparse
import math
import time

import numpy as np
from urllib.parse import urlparse

from robot_bridge.transport.websocket import WebSocketClient
from robot_bridge.transport.udp import UDPClient


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot-url", default="ws://localhost:9946")
    p.add_argument("--amplitude", type=float, default=0.03, help="m, peak offset (default 3cm)")
    p.add_argument("--freq", type=float, default=0.5, help="Hz (default 0.5)")
    p.add_argument("--duration", type=float, default=5.0, help="s (default 5)")
    p.add_argument("--rate", type=float, default=100.0, help="Hz (default 100)")
    p.add_argument("--side", default="right", choices=["left", "right"])
    p.add_argument("--axis", type=int, default=0, help="0=x,1=y,2=z pos, 6=gripper (default 0)")
    p.add_argument("--buffer-delay", type=float, default=0.05,
                   help="delay-estimator buffer_delay (s) to subtract from measured lag (default 0.05)")
    args = p.parse_args()

    ws = WebSocketClient(url=args.robot_url)
    parsed = urlparse(args.robot_url)
    host = parsed.hostname or "127.0.0.1"
    udp_port = (parsed.port or 9946) + 1
    udp = UDPClient()
    dt = 1.0 / args.rate
    offset = 0 if args.side == "left" else 7

    # Read current end pose as the base (the sinusoid oscillates about it).
    resp = ws.call({"cmd": "get_obs", "slave_state_ts": [0.0]})
    slave = np.asarray(resp["obs"]["slave_state"], dtype=float)[0]  # (14,)
    base = slave.copy()
    print(f"base {args.side}_arm pos={base[offset:offset+3].round(4)} "
          f"rpy={base[offset+3:offset+6].round(4)}")
    print(f"probing: {args.side} arm axis {args.axis}, "
          f"A={args.amplitude}m f={args.freq}Hz T={args.duration}s")
    print("WARNING: arm will move ~3cm sinusoid. Ctrl+C to abort.")
    time.sleep(2.0)  # grace period to step back

    t0 = time.time()
    records = []
    try:
        while True:
            t = time.time() - t0
            if t > args.duration:
                break
            # Target = base + sinusoidal offset on the chosen axis.  Other
            # dims (incl. the other arm) held at base.
            action = base.copy()
            val = (base[offset + args.axis]
                   + args.amplitude * math.sin(2 * math.pi * args.freq * t))
            # axis=6 is the gripper (range 0-4.5); clip to valid range.
            if args.axis == 6:
                val = max(0.0, min(4.5, val))
            action[offset + args.axis] = val
            udp.send(host, udp_port,
                     {"cmd": "execute", "ts": time.time(),
                      "action": action.tolist()})
            # Read actual end pose (latest).
            r = ws.call({"cmd": "get_obs", "slave_state_ts": [0.0]})
            actual = np.asarray(r["obs"]["slave_state"], dtype=float)[0]
            records.append((t, action[offset + args.axis], actual[offset + args.axis]))
            elapsed = time.time() - t0 - t
            if elapsed < dt:
                time.sleep(dt - elapsed)
    except KeyboardInterrupt:
        print("\naborted")
    finally:
        # Return to base.
        udp.send(host, udp_port,
                 {"cmd": "execute", "ts": time.time(), "action": base.tolist()})
        time.sleep(0.5)
        ws.close()
        udp.close()

    if len(records) < 20:
        print(f"too few samples ({len(records)}); aborting analysis")
        return

    arr = np.array(records)
    t = arr[:, 0]
    tgt = arr[:, 1]
    act = arr[:, 2]

    # Cross-correlation lag (in samples): slide actual over target, find
    # the offset that maximises correlation.  Positive lag_samples means
    # actual trails target by that many samples.
    tgt_c = tgt - tgt.mean()
    act_c = act - act.mean()
    denom = np.sqrt(np.sum(tgt_c ** 2) * np.sum(act_c ** 2))
    if denom < 1e-12:
        print("signal flat (no motion); cannot measure lag")
        return
    corr = np.correlate(act_c, tgt_c, mode="full")
    lag_samples = corr.argmax() - (len(tgt_c) - 1)
    lag_ms = lag_samples * dt * 1000
    sdk_lag_ms = lag_ms - args.buffer_delay * 1000

    tgt_amp = (tgt.max() - tgt.min()) / 2
    act_amp = (act.max() - act.min()) / 2
    follow_ratio = act_amp / tgt_amp if tgt_amp > 0 else 0.0

    print("\n=== RESULT ===")
    print(f"samples              : {len(records)}")
    print(f"target amplitude     : {tgt_amp:.4f} m")
    print(f"actual amplitude     : {act_amp:.4f} m   (follow ratio {follow_ratio:.3f})")
    print(f"measured lag (xcorr) : {lag_samples} samples = {lag_ms:.1f} ms")
    print(f"  - buffer_delay     : {args.buffer_delay*1000:.1f} ms (delay estimator)")
    print(f"  = SDK/firmware lag  : {sdk_lag_ms:.1f} ms")
    print()
    print("interpretation:")
    print(f"  follow ratio ~1.0 + sdk_lag > 0  -> mech-arm SDK/firmware smoothing lag (the 'half-beat' lag)")
    print(f"  follow ratio << 1                 -> arm NOT following (collision/limit/safety stop)")
    print(f"  sdk_lag ~ 0                       -> lag is NOT here (upstream: teleop filter/limiter)")


if __name__ == "__main__":
    main()
