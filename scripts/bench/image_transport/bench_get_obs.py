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
    """Run a single benchmark, return summary stats dict."""
    for _ in range(warmup):
        resp = client.call(request)
        if resp.get("status") != "ok":
            return None

    times = []
    for i in range(iterations):
        t0 = time.perf_counter()
        resp = client.call(request)
        t1 = time.perf_counter()
        if resp.get("status") != "ok":
            break
        times.append((t1 - t0) * 1000)

    if len(times) < 2:
        return None

    times_sorted = sorted(times)
    return {
        "label": label,
        "samples": len(times),
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "stdev": statistics.stdev(times),
        "min": min(times),
        "max": max(times),
        "p95": times_sorted[int(len(times_sorted) * 0.95)],
        "p99": times_sorted[int(len(times_sorted) * 0.99)],
    }


def main():
    p = argparse.ArgumentParser(description="Benchmark get_obs round-trip latency")
    p.add_argument("--robot-url", default="ws://localhost:9000")
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args()

    client = WebSocketClient(url=args.robot_url, timeout=30.0)

    cases = [
        ({"cmd": "get_obs"}, "no image"),
        ({"cmd": "get_obs", "image_ts": [0.0]}, "raw, native res"),
        (
            {"cmd": "get_obs", "image_ts": [0.0], "image_format": {"encoding": "jpeg", "quality": 90}},
            "jpeg, native res",
        ),
        (
            {"cmd": "get_obs", "image_ts": [0.0], "image_format": {"size": [224, 224]}},
            "raw, 224x224",
        ),
        (
            {"cmd": "get_obs", "image_ts": [0.0], "image_format": {"size": [224, 224], "encoding": "jpeg", "quality": 90}},
            "jpeg, 224x224",
        ),
    ]

    results = []
    try:
        for request, label in cases:
            r = bench(client, request, label, args.iterations, args.warmup)
            if r is not None:
                results.append(r)
    finally:
        client.close()

    print(f"\n{'='*80}")
    print(f"  get_obs round-trip latency  ({args.iterations} iterations, {args.warmup} warmup)")
    print(f"{'='*80}")
    print(f"  {'mode':<22} {'mean':>8} {'median':>8} {'stdev':>8} {'min':>8} {'max':>8} {'p95':>8} {'p99':>8}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for r in results:
        print(
            f"  {r['label']:<22} {r['mean']:8.2f} {r['median']:8.2f} {r['stdev']:8.2f} "
            f"{r['min']:8.2f} {r['max']:8.2f} {r['p95']:8.2f} {r['p99']:8.2f}"
        )
    print(f"  (all values in ms)")


if __name__ == "__main__":
    main()
