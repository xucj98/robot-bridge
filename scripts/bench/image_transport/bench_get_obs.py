#!/usr/bin/env python3
"""Benchmark get_obs round-trip latency from client to robot server.

Measures the time for a single ``get_obs`` request-response cycle over
the WebSocket transport.  Runs N iterations and reports per-iteration
times plus summary statistics (mean / median / p95 / min / max).

Usage:
    python scripts/bench/image_transport/bench_get_obs.py --robot-url ws://192.168.31.174:9000
"""

import argparse
import statistics
import time

from robot_bridge.transport.websocket import WebSocketClient


def bench(client, request, label, iterations, warmup):
    """Run a single benchmark and print results."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    print(f"Warmup ({warmup} requests) ...")
    for _ in range(warmup):
        resp = client.call(request)
        if resp.get("status") != "ok":
            print(f"  ERROR: {resp}")
            return

    print(f"Benchmarking ({iterations} requests) ...")
    times = []
    for i in range(iterations):
        t0 = time.perf_counter()
        resp = client.call(request)
        t1 = time.perf_counter()
        if resp.get("status") != "ok":
            print(f"  [{i}] ERROR: {resp}")
            break
        dt = (t1 - t0) * 1000
        times.append(dt)
        print(f"  [{i:4d}] {dt:8.2f} ms")

    if len(times) < 2:
        print("Not enough samples.")
        return

    times_sorted = sorted(times)
    mean_ms = statistics.mean(times)
    median_ms = statistics.median(times)
    stdev_ms = statistics.stdev(times)
    p95_idx = int(len(times_sorted) * 0.95)
    p99_idx = int(len(times_sorted) * 0.99)
    min_ms = min(times)
    max_ms = max(times)

    print()
    print(f"  samples : {len(times)}")
    print(f"  mean    : {mean_ms:8.2f} ms")
    print(f"  median  : {median_ms:8.2f} ms")
    print(f"  stdev   : {stdev_ms:8.2f} ms")
    print(f"  min     : {min_ms:8.2f} ms")
    print(f"  max     : {max_ms:8.2f} ms")
    print(f"  p95     : {times_sorted[p95_idx]:8.2f} ms")
    print(f"  p99     : {times_sorted[p99_idx]:8.2f} ms")


def main():
    p = argparse.ArgumentParser(description="Benchmark get_obs round-trip latency")
    p.add_argument("--robot-url", default="ws://localhost:9000")
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args()

    client = WebSocketClient(url=args.robot_url, timeout=30.0)

    try:
        bench(
            client,
            {"cmd": "get_obs"},
            "no image",
            args.iterations,
            args.warmup,
        )
        bench(
            client,
            {"cmd": "get_obs", "image_ts": [0.0]},
            "raw, native res",
            args.iterations,
            args.warmup,
        )
        bench(
            client,
            {
                "cmd": "get_obs",
                "image_ts": [0.0],
                "image_format": {"encoding": "jpeg", "quality": 90},
            },
            "jpeg, native res",
            args.iterations,
            args.warmup,
        )
        bench(
            client,
            {
                "cmd": "get_obs",
                "image_ts": [0.0],
                "image_format": {"size": [224, 224]},
            },
            "raw, 224x224",
            args.iterations,
            args.warmup,
        )
        bench(
            client,
            {
                "cmd": "get_obs",
                "image_ts": [0.0],
                "image_format": {"size": [224, 224], "encoding": "jpeg", "quality": 90},
            },
            "jpeg, 224x224",
            args.iterations,
            args.warmup,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
