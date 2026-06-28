#!/usr/bin/env python3
"""Verify SDK timestamp alignment across all data sources.

Collects all 7 streams simultaneously for N seconds, then checks:
  - Are the SDK timestamps on the same clock? (pose vs camera)
  - What's the offset between different sources at "the same wall time"?
  - Are there drift / non-overlapping time ranges?

Each stream runs in its own thread. We record (sdk_ts, wall_ts) pairs
and compare them at the end.
"""

import argparse
import statistics
import threading
import time
from collections import deque

from x2robot import connect


def extract_ts(msg):
    if hasattr(msg, "header") and msg.header is not None:
        if hasattr(msg.header, "stamp") and msg.header.stamp is not None:
            return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
    return None


class Collector:
    """Collect (sdk_ts, wall_ts) pairs from a single stream."""

    def __init__(self, name, stream_factory, duration, extract_fn=None):
        self.name = name
        self.stream_factory = stream_factory
        self.duration = duration
        self.extract_fn = extract_fn or extract_ts
        self.samples = deque()  # (sdk_ts, wall_ts)
        self._stop = threading.Event()

    def run(self):
        stream = self.stream_factory()
        t_start = time.time()
        try:
            for msg in stream:
                if self._stop.is_set():
                    break
                if time.time() - t_start > self.duration:
                    break
                sdk_ts = self.extract_fn(msg)
                wall_ts = time.time()
                if sdk_ts is not None:
                    self.samples.append((sdk_ts, wall_ts))
        except Exception as e:
            print(f"  {self.name} error: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-url", default="x2://127.0.0.1:50051")
    parser.add_argument("--duration", type=float, default=5.0)
    args = parser.parse_args()

    robot = connect(args.sdk_url)
    print(f"Connected. Robot model: {robot.get_robot_model()}")
    print(f"Duration: {args.duration}s\n")

    collectors = {
        "pose_left":    Collector("pose_left",    robot.left_arm.get_end_pose_stream,      args.duration),
        "pose_right":   Collector("pose_right",   robot.right_arm.get_end_pose_stream,     args.duration),
        "image_face":   Collector("image_face",   robot.head_camera.get_rgb_video_stream,  args.duration),
        "image_left":   Collector("image_left",   robot.left_arm_camera.get_video_stream,  args.duration),
        "image_right":  Collector("image_right",  robot.right_arm_camera.get_video_stream, args.duration),
    }

    threads = []
    for c in collectors.values():
        t = threading.Thread(target=c.run, daemon=True)
        threads.append(t)

    t_start = time.time()
    for t in threads:
        t.start()

    for t in threads:
        t.join()

    # --- Report per-stream stats ---
    print(f"{'source':<15} {'frames':>7} {'sdk_fps':>8} {'sdk_start':>14} {'sdk_end':>14} {'wall_offset_ms':>15}")
    print("-" * 80)

    stream_stats = {}
    for name, c in collectors.items():
        n = len(c.samples)
        if n < 2:
            print(f"{name:<15} {n:>7}  (not enough data)")
            continue

        sdk_ts = [s[0] for s in c.samples]
        wall_ts = [s[1] for s in c.samples]
        sdk_fps = (n - 1) / (sdk_ts[-1] - sdk_ts[0]) if sdk_ts[-1] > sdk_ts[0] else 0
        offsets = [w - s for w, s in zip(wall_ts, sdk_ts)]

        stream_stats[name] = {
            "sdk_ts": sdk_ts,
            "wall_ts": wall_ts,
            "sdk_fps": sdk_fps,
            "sdk_start": sdk_ts[0],
            "sdk_end": sdk_ts[-1],
            "wall_offset_mean": statistics.mean(offsets),
        }

        print(f"{name:<15} {n:>7} {sdk_fps:>8.1f} {sdk_ts[0]:>14.3f} {sdk_ts[-1]:>14.3f} {statistics.mean(offsets)*1000:>15.2f}")

    if len(stream_stats) < 2:
        print("\nNot enough data for cross-comparison.")
        return

    # --- Cross-source comparison ---
    print(f"\n{'='*80}")
    print("  Cross-source SDK timestamp alignment")
    print(f"{'='*80}")

    # 1. SDK time range overlap
    print("\n  SDK time ranges:")
    for name, s in stream_stats.items():
        print(f"    {name:<15} [{s['sdk_start']:.3f}, {s['sdk_end']:.3f}]  span={s['sdk_end']-s['sdk_start']:.3f}s")

    # 2. SDK time offset between sources at the same wall time
    # For each pair of sources, find samples with closest wall_ts and compare sdk_ts
    print("\n  SDK timestamp offset between sources (at matched wall times):")
    names = list(stream_stats.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = stream_stats[names[i]]
            b = stream_stats[names[j]]

            # Match by closest wall_ts
            a_wall = a["wall_ts"]
            a_sdk = a["sdk_ts"]
            b_wall = b["wall_ts"]
            b_sdk = b["sdk_ts"]

            # For each a sample, find closest b sample by wall time
            offsets = []
            b_idx = 0
            for aw, asdk in zip(a_wall, a_sdk):
                # Advance b_idx to closest
                while b_idx < len(b_wall) - 1 and abs(b_wall[b_idx + 1] - aw) < abs(b_wall[b_idx] - aw):
                    b_idx += 1
                wall_diff = abs(b_wall[b_idx] - aw)
                if wall_diff < 0.05:  # within 50ms wall time
                    sdk_offset = asdk - b_sdk[b_idx]
                    offsets.append(sdk_offset)

            if offsets:
                print(f"    {names[i]:<13} vs {names[j]:<13}  "
                      f"mean={statistics.mean(offsets)*1000:+.2f}ms  "
                      f"std={statistics.stdev(offsets)*1000:.2f}ms  "
                      f"min={min(offsets)*1000:+.2f}ms  "
                      f"max={max(offsets)*1000:+.2f}ms  "
                      f"matched={len(offsets)}")
            else:
                print(f"    {names[i]:<13} vs {names[j]:<13}  (no matched samples within 50ms)")

    # 3. Check if all sources share the same clock epoch
    print("\n  Clock epoch check (sdk_start differences):")
    base = list(stream_stats.values())[0]["sdk_start"]
    for name, s in stream_stats.items():
        diff = s["sdk_start"] - base
        print(f"    {name:<15} sdk_start - {list(stream_stats.keys())[0]} = {diff*1000:+.2f}ms")


if __name__ == "__main__":
    main()
