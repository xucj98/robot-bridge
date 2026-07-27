"""Action-source telemetry as a ROS2 topic, for the recorded bag.

A recorded episode has to carry *where its actions came from* —
autonomous policy output or a human takeover — and the only way to
put that inside the mcap is a topic ``ros2 bag record`` subscribes to.
This module owns the publisher for ``/robot_bridge/action_source``
(``std_msgs/msg/String``, values in :data:`SOURCES`).

The robot host has no ROS2 environment of its own (everything goes
through ``docker exec``), so the publisher is a resident ``python3 -c``
process inside the recorder container, fed one value per line on
stdin.  Same reason the mode-switch channel is resident: a fresh
``ros2 topic pub`` costs ~1s of startup, which would blur the very
transition boundary this telemetry exists to mark.

All the logic stays here rather than in the container-side script (10
lines, no state): the script publishes exactly what it is told, and
this class decides what and when.  It writes the current value every
``1/hz`` seconds — the heartbeat is not redundant:

  - ``ros2 bag record --topics`` needs the topic to exist when
    recording starts, so the publisher must be up (and publishing)
    from server startup, not from the first transition;
  - frames recorded before the first transition still get a value.

The topic is **latched** (``TRANSIENT_LOCAL``, depth 1): the recorder
subscribes ~1s after ``start_recording`` returns, and without latching
the frames before its first received heartbeat would be labelled
``unknown`` even though the source was long since declared (measured:
7 frames on the first on-robot run).  rosbag2 adapts its subscription
durability to the offer, so it receives the last value the moment it
subscribes.

Robustness (same contract as :mod:`..x1pro_master.ros2_channel`): a
write failure or a dead child respawns on the next heartbeat, every
termination path kills *and* waits (no zombies), and a spawn failure
is logged once and retried — telemetry must never take the server
down with it.
"""

import logging
import shlex
import subprocess
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

ACTION_SOURCE_TOPIC = "/robot_bridge/action_source"

# Scheduler modes, plus the value published before any scheduler has
# spoken (a bag recorded by a scheduler that never declares a source
# reads "unknown" rather than a plausible lie).
SOURCES = ("unknown", "idle", "teleop", "autonomous")

HEARTBEAT_HZ = 2.0

# Container-side script: read a value per line, publish it.  Written
# with double quotes only so shlex.quote can wrap it in single quotes.
_PUBLISHER_SCRIPT = """
import sys
import rclpy
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import String

rclpy.init(args=[])
node = rclpy.create_node("rb_action_source")
qos = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
pub = node.create_publisher(String, "{topic}", qos)
for line in sys.stdin:
    value = line.strip()
    if value:
        pub.publish(String(data=value))
"""


def spawn_in_container(container: str, topic: str = ACTION_SOURCE_TOPIC):
    """Spawn the publisher inside *container* (default spawn factory)."""
    script = _PUBLISHER_SCRIPT.format(topic=topic)
    inner = (
        "source /opt/ros/*/setup.bash 2>/dev/null; "
        f"exec python3 -u -c {shlex.quote(script)}"
    )
    return subprocess.Popen(
        ["docker", "exec", "-i", container, "bash", "-c", inner],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


class ActionSourcePublisher:
    """Publishes the current action source at *hz*, and on every change.

    Args:
        spawn: factory returning a started process with a writable
            ``stdin`` (injected in tests).
        hz: heartbeat frequency.
        initial: value published until the first :meth:`set`.
    """

    def __init__(
        self,
        spawn: Callable[[], subprocess.Popen],
        hz: float = HEARTBEAT_HZ,
        initial: str = "unknown",
    ):
        if initial not in SOURCES:
            raise ValueError(f"unknown action source: {initial!r}")
        self._spawn = spawn
        self._interval = 1.0 / hz
        self._source = initial
        self._proc: Optional[subprocess.Popen] = None
        self._failed = False
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="action_source_pub", daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set(self, source: str):
        """Set the current source and publish it without waiting for
        the next heartbeat (the transition boundary must be tight)."""
        if source not in SOURCES:
            raise ValueError(
                f"unknown action source: {source!r}, valid: {list(SOURCES)}"
            )
        with self._lock:
            changed = source != self._source
            self._source = source
        if changed:
            logger.info("Action source → %s", source)
        self._wake.set()

    def current(self) -> str:
        with self._lock:
            return self._source

    def close(self):
        """Stop the heartbeat and reap the child (idempotent)."""
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=5.0)
        with self._lock:
            self._terminate()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _loop(self):
        while not self._stop.is_set():
            try:
                self._publish_once()
                self._failed = False
            except Exception as e:
                # Log the first failure of a streak only: the heartbeat
                # would otherwise fill the log while a container is down.
                if not self._failed:
                    logger.warning("Action source publish failed: %s", e)
                    self._failed = True
                with self._lock:
                    self._terminate()
            self._wake.wait(self._interval)
            self._wake.clear()

    def _publish_once(self):
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._terminate()
                proc = self._proc = self._spawn()
                logger.info(
                    "Action source publisher spawned (pid=%s)",
                    getattr(proc, "pid", "?"),
                )
            value = self._source
            proc.stdin.write(f"{value}\n".encode())
            proc.stdin.flush()

    def _terminate(self):
        """Kill and reap the child; never leaves a zombie.

        Call with the lock held.
        """
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            logger.warning("Action source publisher did not exit after kill")
