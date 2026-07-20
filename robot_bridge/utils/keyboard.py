"""Non-blocking keyboard listener for interactive scheduler control.

Runs a daemon thread that reads single keystrokes from stdin and
dispatches them to registered handlers.  Designed for terminal usage
where stdin is a TTY.

Key bindings (configured by the caller via ``register``):
    s  — toggle single-step mode
    r  — toggle recording (start / stop)
    Enter — confirm next step in single-step mode
"""

import logging
import sys
import threading

logger = logging.getLogger(__name__)


class KeyboardListener:
    """Background thread that listens for keystrokes on stdin.

    Usage::

        kl = KeyboardListener()
        kl.register("s", lambda: print("s pressed"))
        kl.register("r", lambda: print("r pressed"))
        kl.start()

    ``register`` accepts a single character (or ``"enter"`` for the
    Enter key) and a zero-argument callback.  Callbacks are invoked on
    the listener thread, so they should be fast or offload work to
    another thread.
    """

    def __init__(self):
        self._handlers: dict[str, callable] = {}
        self._thread: threading.Thread | None = None
        self._stop_flag = threading.Event()

    def register(self, key: str, handler: callable) -> None:
        """Register a handler for a key.

        Args:
            key: A single character (e.g. ``"s"``), or ``"enter"`` for
                 the Enter/Return key.
            handler: Zero-argument callable invoked when the key is
                     pressed.
        """
        self._handlers[key] = handler

    def start(self) -> None:
        """Start the background listener thread.

        No-op when stdin is not a tty (headless batch runs): there is
        no keyboard to listen to, and termios would fail.
        """
        if self._thread is not None:
            return
        import sys
        if not sys.stdin.isatty():
            logger.info("stdin is not a tty, keyboard shortcuts disabled")
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._run, name="keyboard", daemon=True)
        self._thread.start()
        logger.info("KeyboardListener started")

    def stop(self) -> None:
        """Signal the listener to stop and wait for terminal restore."""
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        import tty
        import termios

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not self._stop_flag.is_set():
                import select

                ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                if not ready:
                    continue
                ch = sys.stdin.read(1)
                if ch == "\r" or ch == "\n":
                    key = "enter"
                else:
                    key = ch.lower()
                handler = self._handlers.get(key)
                if handler is not None:
                    try:
                        handler()
                    except Exception:
                        logger.exception("Error in keyboard handler for key %r", key)
        except Exception:
            logger.exception("KeyboardListener error")
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                logger.exception("Failed to restore terminal settings")
            logger.info("KeyboardListener stopped")
