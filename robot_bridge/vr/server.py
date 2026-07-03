"""VR server — exposes PICO XR state over the robot_bridge transport layer.

Wraps ``xrobotoolkit_sdk`` (XRoboToolkit-PC-Service-Pybind) as a passive
request-response ``TransportServer``.  A teleop scheduler connects as a
``WebSocketClient`` and pulls VR observations via ``get_obs``.

This server owns the PICO SDK lifecycle (``xrt.init`` / ``xrt.close``); the
client side never imports ``xrt``.  ``xrt`` is imported lazily so the module
imports without the SDK installed — only the running server process needs the
PC-Service environment (``LD_LIBRARY_PATH`` + a running ``RoboticsServiceProcess``).

Protocol
--------
    {"cmd": "get_obs", "fields": ["controller", "hand", "body", "motion"]}
        -> {"status": "ok", "vr": { ... }}

    {"cmd": "get_status"}
        -> {"status": "ok", "source": "pico", "time_stamp_ns": int}

``fields`` selects which data groups are pulled; each maps to a subset of xrt
calls so unused groups cost nothing.  Default ``["controller"]`` returns only
the teleop-essential set (controller/headset poses, grips, triggers, axes,
buttons).  ``"hand"`` / ``"body"`` / ``"motion"`` add finger-joint /
full-body / tracker data respectively.  ``time_stamp_ns`` is always included
and doubles as a data-valid flag (0 == no PICO data yet).

All xrt state is cached in C++ globals updated by ``OnPXREAClientCallback``;
the methods here just synchronously read that cache (fast, non-blocking).
"""

import argparse
import importlib
import logging
from typing import Any, Dict, List

import numpy as np

from robot_bridge.transport.websocket import WebSocketServer

logger = logging.getLogger(__name__)


_SOURCES = {
    "pico": "robot_bridge.vr.server:PicoVrSource",
}

_FIELD_GROUPS = ("controller", "hand", "body", "motion")


class PicoVrSource:
    """Wraps ``xrobotoolkit_sdk`` with lazy import and init/close lifecycle.

    Args:
        params: source-specific params dict (reserved for future use, e.g.
            device filters).  Currently unused.
    """

    def __init__(self, params: Dict[str, Any] = None):
        self._params = params or {}
        self._xrt = None
        self._initialized = False

    def start(self):
        """Import xrt and call ``xrt.init()``.  Idempotent."""
        if self._initialized:
            return
        import xrobotoolkit_sdk as xrt

        self._xrt = xrt
        xrt.init()
        self._initialized = True
        logger.info("PICO VR source initialized (xrt.init)")

    def stop(self):
        """Call ``xrt.close()``.  Safe to call multiple times."""
        if self._initialized and self._xrt is not None:
            try:
                self._xrt.close()
            except Exception:
                logger.exception("xrt.close error")
            self._initialized = False
            self._xrt = None

    @property
    def xrt(self):
        if not self._initialized or self._xrt is None:
            raise RuntimeError("VR source not started; call start() first")
        return self._xrt

    def get_obs(self, fields: List[str]) -> Dict[str, Any]:
        """Read the requested data groups from the xrt cache.

        Args:
            fields: subset of ``_FIELD_GROUPS``.  Unknown entries are
                rejected by the server handler before reaching here.

        Returns:
            Flat dict of named arrays / scalars.  ``time_stamp_ns`` is
            always present.
        """
        xrt = self.xrt
        fields = fields or ["controller"]
        out: Dict[str, Any] = {"time_stamp_ns": int(xrt.get_time_stamp_ns())}

        if "controller" in fields:
            out.update(self._get_controller(xrt))
        if "hand" in fields:
            out.update(self._get_hand(xrt))
        if "body" in fields:
            out.update(self._get_body(xrt))
        if "motion" in fields:
            out.update(self._get_motion(xrt))
        return out

    @staticmethod
    def _get_controller(xrt) -> Dict[str, Any]:
        return {
            "left_controller_pose":  np.asarray(xrt.get_left_controller_pose(),  dtype=np.float32),
            "right_controller_pose": np.asarray(xrt.get_right_controller_pose(), dtype=np.float32),
            "headset_pose":          np.asarray(xrt.get_headset_pose(),          dtype=np.float32),
            "left_grip":  float(xrt.get_left_grip()),
            "right_grip": float(xrt.get_right_grip()),
            "left_trigger":  float(xrt.get_left_trigger()),
            "right_trigger": float(xrt.get_right_trigger()),
            "left_axis":  np.asarray(xrt.get_left_axis(),  dtype=np.float32),
            "right_axis": np.asarray(xrt.get_right_axis(), dtype=np.float32),
            "left_axis_click":  bool(xrt.get_left_axis_click()),
            "right_axis_click": bool(xrt.get_right_axis_click()),
            "left_menu_button":  bool(xrt.get_left_menu_button()),
            "right_menu_button": bool(xrt.get_right_menu_button()),
            "a_button": bool(xrt.get_A_button()),
            "b_button": bool(xrt.get_B_button()),
            "x_button": bool(xrt.get_X_button()),
            "y_button": bool(xrt.get_Y_button()),
        }

    @staticmethod
    def _get_hand(xrt) -> Dict[str, Any]:
        return {
            "left_hand_tracking_state":  np.asarray(xrt.get_left_hand_tracking_state(),  dtype=np.float32),
            "left_hand_is_active":       int(xrt.get_left_hand_is_active()),
            "right_hand_tracking_state": np.asarray(xrt.get_right_hand_tracking_state(), dtype=np.float32),
            "right_hand_is_active":      int(xrt.get_right_hand_is_active()),
        }

    @staticmethod
    def _get_body(xrt) -> Dict[str, Any]:
        available = bool(xrt.is_body_data_available())
        out: Dict[str, Any] = {
            "body_data_available": available,
            "body_timestamp_ns": int(xrt.get_body_timestamp_ns()),
        }
        if available:
            out["body_joints_pose"]         = np.asarray(xrt.get_body_joints_pose(),         dtype=np.float32)
            out["body_joints_velocity"]     = np.asarray(xrt.get_body_joints_velocity(),     dtype=np.float32)
            out["body_joints_acceleration"] = np.asarray(xrt.get_body_joints_acceleration(), dtype=np.float32)
            out["body_joints_timestamp"]    = np.asarray(xrt.get_body_joints_timestamp(),    dtype=np.int64)
        return out

    @staticmethod
    def _get_motion(xrt) -> Dict[str, Any]:
        n = int(xrt.num_motion_data_available())
        out: Dict[str, Any] = {
            "num_motion_data_available": n,
            "motion_timestamp_ns": int(xrt.get_motion_timestamp_ns()),
        }
        if n > 0:
            out["motion_trackers_pose"]         = np.asarray(xrt.get_motion_tracker_pose(),         dtype=np.float32)
            out["motion_trackers_velocity"]     = np.asarray(xrt.get_motion_tracker_velocity(),     dtype=np.float32)
            out["motion_trackers_acceleration"] = np.asarray(xrt.get_motion_tracker_acceleration(), dtype=np.float32)
            out["motion_tracker_serial_numbers"] = list(xrt.get_motion_tracker_serial_numbers())
        return out


def create_vr_source(config: Dict[str, Any]) -> PicoVrSource:
    """Instantiate a VR source from a config dict.

    Config format::

        source: pico
        params: {...}
    """
    name = config.get("source", "pico")
    params = config.get("params", {})
    if name not in _SOURCES:
        raise ValueError(f"Unknown VR source: {name}")
    module_path, cls_name = _SOURCES[name].split(":")
    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)
    return cls(params)


class VrServer:
    """VR server: ties the xrt lifecycle to ``serve_forever`` / ``shutdown``.

    The underlying ``WebSocketServer`` is stateless; this wrapper ensures
    ``xrt.init()`` runs before serving and ``xrt.close()`` runs on shutdown.
    """

    def __init__(self, source: PicoVrSource, host: str = "0.0.0.0", port: int = 9100):
        self._source = source
        self._ws = WebSocketServer(self._handler, host=host, port=port)

    def _handler(self, request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = request.get("cmd")

            if cmd == "get_obs":
                fields = request.get("fields") or ["controller"]
                if isinstance(fields, str):
                    fields = [fields]
                unknown = [f for f in fields if f not in _FIELD_GROUPS]
                if unknown:
                    return {"status": "error", "message": f"Unknown fields: {unknown}"}
                vr = self._source.get_obs(fields)
                return {"status": "ok", "vr": vr}

            if cmd == "get_status":
                return {
                    "status": "ok",
                    "source": "pico",
                    "time_stamp_ns": int(self._source.xrt.get_time_stamp_ns()),
                }

            return {"status": "error", "message": f"Unknown cmd: {cmd}"}
        except Exception as e:
            logger.exception("VR handler error")
            return {"status": "error", "message": str(e)}

    def serve_forever(self) -> None:
        self._source.start()
        try:
            self._ws.serve_forever()
        finally:
            self._source.stop()

    def shutdown(self) -> None:
        self._ws.shutdown()


def create_vr_server(source: PicoVrSource, host: str = "0.0.0.0", port: int = 9100) -> VrServer:
    """Create a VR server wrapping the given source."""
    return VrServer(source, host=host, port=port)


def create_vr_server_from_config(
    config: Dict[str, Any],
    host: str = "0.0.0.0",
    port: int = 9100,
) -> VrServer:
    """Create a VR server from a config dict (see ``create_vr_source``)."""
    source = create_vr_source(config)
    return create_vr_server(source, host=host, port=port)


def main():
    p = argparse.ArgumentParser(description="VR server (PICO PC-Service)")
    p.add_argument("--config", default=None, help="Path to VR source config YAML (optional)")
    p.add_argument("--source", default="pico", help="VR source name (default: pico)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=9100)
    p.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Config overrides: key=value (YAML-parsed), e.g. params.foo=bar",
    )
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    from robot_bridge.config import load_config, apply_overrides

    if args.config:
        config = load_config(args.config)
    else:
        config = {"source": args.source, "params": {}}
    config = apply_overrides(config, args.overrides)

    server = create_vr_server_from_config(config, host=args.host, port=args.port)
    logger.info(
        "VR server starting (source=%s, host=%s, port=%d)",
        config.get("source", "pico"), args.host, args.port,
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
