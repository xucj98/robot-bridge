#!/usr/bin/env python3
"""Benchmark: 3-thread version — pose producer, gripper producer, matcher.

For comparison with the 2-thread version.
"""

import argparse
import statistics
import threading
import time
from collections import Counter, deque

from x2robot import connect


class StreamPair3T:
    """3-thread: pose producer, gripper producer, independent matcher."""

    def __init__(self, pose_stream_factory, gripper_stream_factory, duration):
        self.pose_stream_factory = pose_stream_factory
        self.gripper_stream_factory = gripper_stream_factory
        self.duration = duration

        self.pose_queue = deque()
        self.gripper_queue = deque()
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)

        self.matched_ts = deque()
        self.matched_wall = deque()
        self.pose_qlens = deque()
        self.gripper_qlens = deque()

        self._stop = threading.Event()

    def _pose_producer(self):
        stream = self.pose_stream_factory()
        try:
            for msg in stream:
                if self._stop.is_set():
                    break
                ts = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
                with self.cv:
                    self.pose_queue.append(ts)
                    self.cv.notify()
        except Exception as e:
            print(f"  pose producer error: {e}")

    def _gripper_producer(self):
        stream = self.gripper_stream_factory()
        t_start = time.time()
        try:
            for msg in stream:
                if self._stop.is_set():
                    break
                if time.time() - t_start > self.duration:
                    break
                w = time.time()
                with self.cv:
                    self.gripper_queue.append(w)
                    self.cv.notify()
        except Exception as e:
            print(f"  gripper producer error: {e}")

    def _matcher(self):
        t_start = time.time()
        try:
            while not self._stop.is_set():
                with self.cv:
                    while not (self.pose_queue and self.gripper_queue):
                        if self._stop.is_set():
                            return
                        if time.time() - t_start > self.duration:
                            return
                        self.cv.wait(timeout=0.001)
                        if time.time() - t_start > self.duration:
                            return

                    pose_qlen = len(self.pose_queue)
                    gripper_qlen = len(self.gripper_queue)

                    ts = self.pose_queue.popleft()
                    w = self.gripper_queue.popleft()

                self.matched_ts.append(ts)
                self.matched_wall.append(w)
                self.pose_qlens.append(pose_qlen)
                self.gripper_qlens.append(gripper_qlen)
        except Exception as e:
            print(f"  matcher error: {e}")

    def run(self):
        tp = threading.Thread(target=self._pose_producer, daemon=True)
        tg = threading.Thread(target=self._gripper_producer, daemon=True)
        tm = threading.Thread(target=self._matcher, daemon=True)
        tp.start()
        tg.start()
        tm.start()

        tm.join()
        self._stop.set()
        with self.cv:
            self.cv.notify_all()
        tp.join(timeout=2.0)
        tg.join(timeout=2.0)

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

        backlogs = [ql - 1 for ql in pose_qlens if ql > 1]
        result["backlog_count"] = len(backlogs)
        result["backlog_dist"] = dict(sorted(Counter(backlogs).items()))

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
    print(f"\n{'#'*60}")
    print(f"  3-THREAD VERSION")
    print(f"{'#'*60}")

    pair_l = StreamPair3T(
        robot.left_arm.get_end_pose_stream,
        robot.left_gripper.get_position_stream,
        args.duration,
    )
    result_l = pair_l.run()
    print_result("left: end_pose_stream ↔ left_gripper", result_l)

    pair_r = StreamPair3T(
        robot.right_arm.get_end_pose_stream,
        robot.right_gripper.get_position_stream,
        args.duration,
    )
    result_r = pair_r.run()
    print_result("right: end_pose_stream ↔ right_gripper", result_r)

    print("\nDone.")


if __name__ == "__main__":
    main()
