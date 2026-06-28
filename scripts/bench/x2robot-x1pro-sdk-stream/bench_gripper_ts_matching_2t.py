#!/usr/bin/env python3
"""Benchmark: use end_pose stream SDK timestamps for gripper data.

Strategy (two threads):
  - pose thread: consumes pose_stream, pushes ts into pose_queue.
  - gripper thread: consumes gripper_stream, pushes wall_time into gripper_queue,
    then drains: while both queues non-empty, pop one each, record queue lens.

This way gripper_queue length reflects the true deficit (how many gripper
frames arrived before a matching pose frame).
"""

import argparse
import statistics
import threading
import time
from collections import Counter, deque

from x2robot import connect


class StreamPair:
    """Pair an end_pose stream (with SDK ts) with a gripper stream (no ts).

    Two threads:
      - pose thread:    pose_stream → pose_queue (ts,)
      - gripper thread: gripper_stream → gripper_queue (wall_time,)
                        then drain: while both queues non-empty, match.

    At match time:
      - pose_queue_len (before pop) = pose backlog
      - gripper_queue_len (before pop) = gripper deficit (how many gripper
        frames were waiting for a pose frame)
    """

    def __init__(self, pose_stream_factory, gripper_stream_factory, duration):
        self.pose_stream_factory = pose_stream_factory
        self.gripper_stream_factory = gripper_stream_factory
        self.duration = duration

        self.pose_queue = deque()
        self.gripper_queue = deque()
        self.lock = threading.Lock()

        self.matched_ts = deque()
        self.matched_wall = deque()
        self.pose_qlens = deque()
        self.gripper_qlens = deque()

        self._stop = threading.Event()

    def _pose_thread(self):
        stream = self.pose_stream_factory()
        try:
            for msg in stream:
                if self._stop.is_set():
                    break
                ts = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
                with self.lock:
                    self.pose_queue.append(ts)
        except Exception as e:
            print(f"  pose thread error: {e}")

    def _gripper_thread(self):
        stream = self.gripper_stream_factory()
        t_start = time.time()
        try:
            for msg in stream:
                if self._stop.is_set():
                    break
                if time.time() - t_start > self.duration:
                    break

                w = time.time()

                with self.lock:
                    self.gripper_queue.append(w)

                    # Drain: match as many pairs as possible
                    while self.pose_queue and self.gripper_queue:
                        pose_qlen = len(self.pose_queue)
                        gripper_qlen = len(self.gripper_queue)

                        ts = self.pose_queue.popleft()
                        gw = self.gripper_queue.popleft()

                        self.matched_ts.append(ts)
                        self.matched_wall.append(gw)
                        self.pose_qlens.append(pose_qlen)
                        self.gripper_qlens.append(gripper_qlen)
        except Exception as e:
            print(f"  gripper thread error: {e}")

    def run(self):
        tp = threading.Thread(target=self._pose_thread, daemon=True)
        tg = threading.Thread(target=self._gripper_thread, daemon=True)
        tp.start()
        tg.start()

        tg.join()
        self._stop.set()
        tp.join(timeout=2.0)

        return self._analyze()

    def _analyze(self):
        n = len(self.matched_ts)
        if n < 2:
            return {"n": n}

        ts_values = list(self.matched_ts)

        sdk_intervals = [ts_values[i + 1] - ts_values[i] for i in range(len(ts_values) - 1)]
        sdk_elapsed = ts_values[-1] - ts_values[0]
        sdk_fps = (len(ts_values) - 1) / sdk_elapsed if sdk_elapsed > 0 else 0

        result = {"n": n}
        result["sdk_fps"] = sdk_fps
        result["sdk_interval_mean_ms"] = statistics.mean(sdk_intervals) * 1000
        result["sdk_interval_min_ms"] = min(sdk_intervals) * 1000
        result["sdk_interval_max_ms"] = max(sdk_intervals) * 1000
        result["sdk_interval_std_ms"] = statistics.stdev(sdk_intervals) * 1000

        wall_values = list(self.matched_wall)
        wall_intervals = [wall_values[i + 1] - wall_values[i] for i in range(len(wall_values) - 1)]
        result["wall_interval_mean_ms"] = statistics.mean(wall_intervals) * 1000
        result["wall_interval_min_ms"] = min(wall_intervals) * 1000
        result["wall_interval_max_ms"] = max(wall_intervals) * 1000
        result["wall_interval_std_ms"] = statistics.stdev(wall_intervals) * 1000

        pose_qlens = list(self.pose_qlens)
        gripper_qlens = list(self.gripper_qlens)

        result["pose_qlen_mean"] = statistics.mean(pose_qlens)
        result["pose_qlen_dist"] = dict(sorted(Counter(pose_qlens).items()))

        result["gripper_qlen_mean"] = statistics.mean(gripper_qlens)
        result["gripper_qlen_dist"] = dict(sorted(Counter(gripper_qlens).items()))

        # pose_qlen > 1 → pose was ahead (backlog)
        backlogs = [ql - 1 for ql in pose_qlens if ql > 1]
        result["backlog_count"] = len(backlogs)
        result["backlog_dist"] = dict(sorted(Counter(backlogs).items()))

        # gripper_qlen > 1 → gripper was ahead (deficit: pose behind)
        deficits = [ql - 1 for ql in gripper_qlens if ql > 1]
        result["deficit_count"] = len(deficits)
        result["deficit_dist"] = dict(sorted(Counter(deficits).items()))

        return result


def print_result(name, result):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    if result["n"] < 2:
        print(f"  Not enough matches: {result['n']}")
        return

    print(f"  matched frames:   {result['n']}")
    print(f"  assigned SDK FPS: {result['sdk_fps']:.1f}")
    print(f"  SDK interval:     mean={result['sdk_interval_mean_ms']:.2f}ms"
          f"  min={result['sdk_interval_min_ms']:.2f}ms"
          f"  max={result['sdk_interval_max_ms']:.2f}ms"
          f"  std={result['sdk_interval_std_ms']:.2f}ms")
    print(f"  wall interval:    mean={result['wall_interval_mean_ms']:.2f}ms"
          f"  min={result['wall_interval_min_ms']:.2f}ms"
          f"  max={result['wall_interval_max_ms']:.2f}ms"
          f"  std={result['wall_interval_std_ms']:.2f}ms")
    print(f"  pose qlen:        mean={result['pose_qlen_mean']:.2f}  dist={result['pose_qlen_dist']}")
    print(f"  gripper qlen:     mean={result['gripper_qlen_mean']:.2f}  dist={result['gripper_qlen_dist']}")
    print(f"  backlog (pose ahead):    count={result['backlog_count']}  dist={result['backlog_dist']}")
    print(f"  deficit (gripper ahead): count={result['deficit_count']}  dist={result['deficit_dist']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-url", default="x2://127.0.0.1:50051")
    parser.add_argument("--duration", type=float, default=5.0)
    args = parser.parse_args()

    robot = connect(args.sdk_url)
    print(f"Connected. Robot model: {robot.get_robot_model()}")
    print(f"Duration per stream: {args.duration}s")

    pair_l = StreamPair(
        robot.left_arm.get_end_pose_stream,
        robot.left_gripper.get_position_stream,
        args.duration,
    )
    result_l = pair_l.run()
    print_result("left: end_pose_stream ↔ left_gripper", result_l)

    pair_r = StreamPair(
        robot.right_arm.get_end_pose_stream,
        robot.right_gripper.get_position_stream,
        args.duration,
    )
    result_r = pair_r.run()
    print_result("right: end_pose_stream ↔ right_gripper", result_r)

    print("\nDone.")


if __name__ == "__main__":
    main()
