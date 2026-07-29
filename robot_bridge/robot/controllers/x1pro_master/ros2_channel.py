"""Persistent shell channel for low-latency ROS2 service calls.

A one-shot ``docker exec + bash + source setup.bash`` round trip
costs ~1-2s, of which the ROS2 service call itself is only
~0.1-0.2s.  This channel keeps one long-lived ``docker exec -i
<container> bash`` with the ROS2 environment sourced once; each call
writes a command to its stdin and reads the output back up to an
end marker, so mode switches pay only the service-call time.

Robustness contract (master-follow-takeover.md §4.1):

  - **No zombies**: the Popen handle is owned here; every
    termination path (close, respawn, failed spawn) kills and waits
    the child.
  - **Self-healing**: a write failure / stdout EOF / read timeout
    (container restart, docker daemon restart) kills the shell,
    respawns it, and retries the command once.
  - Failure after the retry raises :class:`Ros2ChannelError`; the
    caller falls back to the one-shot path.
  - **Non-blocking startup**: prewarm failures are the caller's to
    log-and-continue — ``ensure()`` raising must not prevent the
    server from starting.

The channel is command-agnostic (it runs any shell command and
returns its output); the switch-mode command lives in the
controller.
"""

import logging
import os
import select
import subprocess
import threading
import time
from typing import List, Optional

logger = logging.getLogger(__name__)


class Ros2ChannelError(RuntimeError):
    """The persistent channel could not run the command."""


class Ros2SwitchChannel:
    """A persistent shell with the ROS2 environment sourced once.

    Args:
        command: argv of the shell to keep alive, e.g.
            ``["docker", "exec", "-i", container, "bash"]``.
        setup_cmd: command sourced once per spawn (must exit 0).
        spawn_timeout: seconds allowed for spawn + setup (sourcing
            ROS2 setup.bash is slow).
        call_timeout: seconds allowed per command.
    """

    def __init__(
        self,
        command: List[str],
        setup_cmd: str,
        spawn_timeout: float = 30.0,
        call_timeout: float = 10.0,
    ):
        self._command = list(command)
        self._setup_cmd = setup_cmd
        self._spawn_timeout = spawn_timeout
        self._call_timeout = call_timeout
        self._proc: Optional[subprocess.Popen] = None
        self._readbuf = b""
        self._seq = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ensure(self):
        """Spawn the shell now (prewarm).  Raises on failure."""
        with self._lock:
            self._ensure_alive()

    def run(self, cmd: str, timeout: Optional[float] = None) -> str:
        """Run *cmd* in the persistent shell and return its output.

        Retries once through a respawn on any channel failure; raises
        :class:`Ros2ChannelError` if the retry also fails.  A non-zero
        exit code of *cmd* itself is also a :class:`Ros2ChannelError`
        (output included).
        """
        timeout = timeout if timeout is not None else self._call_timeout
        with self._lock:
            last_err: Optional[Exception] = None
            for attempt in range(2):
                try:
                    self._ensure_alive()
                    return self._exchange(cmd, timeout)
                except (Ros2ChannelError, OSError, ValueError) as e:
                    last_err = e
                    logger.warning(
                        "ROS2 channel attempt %d failed: %s", attempt + 1, e
                    )
                    self._terminate()
            raise Ros2ChannelError(f"channel failed after respawn: {last_err}")

    def close(self):
        """Kill the shell and reap it (idempotent)."""
        with self._lock:
            self._terminate()

    # ------------------------------------------------------------------
    # Internals (call with the lock held)
    # ------------------------------------------------------------------
    def _ensure_alive(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self._terminate()
        logger.info("ROS2 channel: spawning %s", " ".join(self._command))
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self._readbuf = b""
        try:
            self._exchange(self._setup_cmd, self._spawn_timeout)
        except Exception:
            self._terminate()
            raise
        logger.info("ROS2 channel ready")

    def _exchange(self, cmd: str, timeout: float) -> str:
        """Write one command, read output until the end marker."""
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise Ros2ChannelError("channel not spawned")

        self._seq += 1
        marker = f"__RB_DONE_{self._seq}__"
        proc.stdin.write(f"{cmd}\necho {marker}:$?\n".encode())
        proc.stdin.flush()

        deadline = time.time() + timeout
        lines: List[str] = []
        while True:
            line = self._readline(deadline)
            if line.startswith(marker):
                rc_text = line[len(marker) + 1:].strip()
                output = "\n".join(lines)
                if rc_text != "0":
                    raise Ros2ChannelError(
                        f"command exited {rc_text or '?'}: {output}"
                    )
                return output
            lines.append(line)

    def _readline(self, deadline: float) -> str:
        proc = self._proc
        while b"\n" not in self._readbuf:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise Ros2ChannelError("read timeout")
            ready, _, _ = select.select([proc.stdout], [], [], remaining)
            if not ready:
                raise Ros2ChannelError("read timeout")
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                raise Ros2ChannelError("shell EOF (process died)")
            self._readbuf += chunk
        line, self._readbuf = self._readbuf.split(b"\n", 1)
        return line.decode(errors="replace").rstrip("\r")

    def _terminate(self):
        """Kill and reap the child; never leaves a zombie."""
        proc = self._proc
        self._proc = None
        self._readbuf = b""
        if proc is None:
            return
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            logger.warning("ROS2 channel: child did not exit after kill")
