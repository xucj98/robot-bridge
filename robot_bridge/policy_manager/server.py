"""Policy manager control plane — JSON WebSocket API + operator web UI.

Same shape as the scheduler's ``scheduler/control.py``: one port serves
the static page (plain HTTP GET) and the JSON WebSocket protocol::

    {"id": 1, "cmd": "status"}                       → full state snapshot
    {"id": 2, "cmd": "scan_remote", "backend": "openpi", "host": "zx-data"}
    {"id": 9, "cmd": "add_source",    "backend": ..., "url": "host:/path",
              "alias": null}
    {"id": 10, "cmd": "remove_source", "backend": ..., "host": "zx-data"}
    {"id": 3, "cmd": "sync",   "backend": ..., "host": ..., "path": "g/r/s"}
    {"id": 4, "cmd": "refresh_metadata", "backend": ..., "host": ..., "path": ...}
    {"id": 5, "cmd": "cancel_sync", "job_id": 3}
    {"id": 5, "cmd": "deploy", "backend": ..., "host": ..., "path": ...,
              "port": 8947, "gpu": "1", "memory_gb": 8, "replace": false,
              "policy_config": null}
    {"id": 6, "cmd": "stop_instance",  "port": 8947}
    {"id": 7, "cmd": "delete_local", "backend": ..., "host": ..., "path": ...}
    {"id": 8, "cmd": "get_log", "target": "manager"|"policy", "port": 8947}

``deploy`` without ``port`` allocates the lowest free port ≥ the base
port; with a port already serving a live instance it needs
``replace: true``.  Port conflicts come back as structured errors
(``reason``/``suggested_port``) so the page can offer a fix instead of
the manager silently picking another port.

``add_source``/``remove_source`` edit the train server list, which is
runtime state persisted under ckpt_root rather than config (see
``sources``).

Mutual exclusion is enforced here (deploy on a busy port, delete of a
deployed/syncing model, duplicate sync, removing a server mid-sync) —
the UI's disabled buttons are a hint, not the defence.
"""

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from robot_bridge.policy_manager import remote
from robot_bridge.policy_manager import sources as sources_mod
from robot_bridge.policy_manager.backends import is_legacy_step_dir, load_backend_specs
from robot_bridge.policy_manager.runner import InstanceRegistry, PortInUse
from robot_bridge.policy_manager.sources import TrainSource, parse_train_url
from robot_bridge.policy_manager.store import LocalStore
from robot_bridge.policy_manager.sync import SyncManager

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _cache_entry(source: TrainSource) -> Dict[str, Any]:
    """Fresh (never scanned) remote-cache entry for one train server."""
    return {"root": source.root, "ssh_host": source.ssh_host,
            "scanned_at": None, "error": None, "models": []}


class PolicyManager:
    """Business logic behind the control plane (transport-independent)."""

    def __init__(self, config: Dict[str, Any], repo_root: Optional[Path] = None,
                 registry: Optional[InstanceRegistry] = None,
                 sync: Optional[SyncManager] = None):
        self._specs = load_backend_specs(config)
        if not self._specs:
            raise ValueError("no backends configured")
        self._stores = {name: LocalStore(spec) for name, spec in self._specs.items()}
        self._sync = sync or SyncManager(
            max_concurrent=int(config.get("max_concurrent_syncs", 2)))
        self._registry = registry or InstanceRegistry(
            repo_root or _REPO_ROOT,
            probe_timeout_s=float(config.get("probe_timeout_s", 180)),
        )
        self._disk_reserve = float(config.get("disk_reserve_gb", 20)) * 1e9
        # {backend: {alias: {"root", "ssh_host", "scanned_at", "error", "models"}}}
        # Also guards mutation of spec.sources (add/remove_source).
        self._remote_lock = threading.Lock()
        self._remote_cache: Dict[str, Dict[str, Dict[str, Any]]] = {
            name: {s.alias: _cache_entry(s) for s in spec.sources}
            for name, spec in self._specs.items()
        }

    @property
    def registry(self) -> InstanceRegistry:
        return self._registry

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------
    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = request.get("cmd")
        handler = getattr(self, f"handle_{cmd}", None) if isinstance(cmd, str) else None
        if handler is None or not cmd or cmd.startswith("_"):
            return {"status": "error", "message": f"unknown cmd: {cmd}"}
        try:
            return handler(request)
        except PortInUse as e:
            return {"status": "error", "reason": e.reason, "port": e.port,
                    "instance": e.instance,
                    "suggested_port": self._registry.suggested_port(),
                    "message": str(e)}
        except (ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
            return {"status": "error", "message": str(e)}

    def _spec(self, request):
        name = request.get("backend")
        if name not in self._specs:
            raise KeyError(f"unknown backend: {name}")
        return self._specs[name]

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def handle_status(self, request: Dict[str, Any]) -> Dict[str, Any]:
        instances = self._registry.statuses()
        ports_by_model: Dict[tuple, list] = {}
        for inst in instances:
            if inst["state"] in ("starting", "running", "stopping"):
                key = (inst["backend"], inst["host"], inst["path"])
                ports_by_model.setdefault(key, []).append(inst["port"])

        local = []
        local_state = {}   # (backend, host, path) -> complete|incomplete
        for name, store in self._stores.items():
            for m in store.scan():
                key = (name, m.host, m.path)
                local_state[key] = "complete" if m.complete else "incomplete"
                local.append({
                    **m.to_dict(), "backend": name,
                    "instances": sorted(ports_by_model.get(key, [])),
                    "syncing": self._sync.is_syncing(name, m.host, m.path),
                })
        with self._remote_lock:
            remote_view = {}
            for name, hosts in self._remote_cache.items():
                remote_view[name] = {}
                for alias, entry in hosts.items():
                    models = []
                    for m in entry["models"]:
                        key = (name, alias, m["path"])
                        if self._sync.is_syncing(name, alias, m["path"]):
                            state = "syncing"
                        else:
                            state = local_state.get(key, "absent")
                        models.append({**m, "local_state": state})
                    remote_view[name][alias] = {**entry, "models": models}
        return {
            "status": "ok",
            "state": {
                "instances": instances,
                "gpus": [g.to_dict() for g in self._registry.inventory.get()],
                "port_base": self._registry.port_base,
                "suggested_port": self._registry.suggested_port(),
                "suggested_gpu": self._registry.suggested_gpu(),
                "jobs": self._sync.jobs(),
                "local": local,
                "remote": remote_view,
                "disk": {name: store.disk_free() for name, store in self._stores.items()},
                "disk_reserve": self._disk_reserve,
                "backends": {
                    name: {"gpu_memory_env": spec.gpu_memory_env}
                    for name, spec in sorted(self._specs.items())
                },
                "now": time.time(),
            },
        }

    def handle_scan_remote(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Blocking scan (seconds).  Only an explicit request hits ssh —
        the train server is shared infrastructure, no background polling."""
        backends = [request["backend"]] if request.get("backend") else list(self._specs)
        errors = []
        for name in backends:
            spec = self._specs[name]
            sources = spec.sources
            if request.get("host"):
                sources = [spec.source(request["host"])]
            for source in sources:
                try:
                    models = [m.to_dict() for m in remote.scan(source)]
                    entry = {"root": source.root, "scanned_at": time.time(),
                             "error": None, "models": models}
                except Exception as e:
                    logger.warning("Scan failed for %s: %s", source.alias, e)
                    entry = None
                    errors.append(f"{source.alias}: {e}")
                with self._remote_lock:
                    cached = self._remote_cache[name].setdefault(
                        source.alias, _cache_entry(source))
                    if entry is not None:
                        cached.update(entry)
                    else:
                        cached["error"] = errors[-1]
        if errors:
            return {"status": "error", "message": "; ".join(errors)}
        return {"status": "ok"}

    def handle_add_source(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Add a train server to the saved list (see ``sources``).

        The initial scan doubles as the reachability check: a server we
        cannot list is not worth persisting, so nothing is written unless
        it succeeds.
        """
        spec = self._spec(request)
        url = str(request.get("url") or "").strip()
        if not url:
            raise ValueError("url is required (host:/absolute/path)")
        source = parse_train_url(url, alias=str(request.get("alias") or "").strip() or None)
        sources_mod.validate_alias(source.alias)
        if any(s.alias == source.alias for s in spec.sources):
            raise ValueError(
                f"train server {source.alias} already exists — pass a different "
                "alias to keep two roots on the same host apart")
        try:
            models = [m.to_dict() for m in remote.scan(source)]
        except Exception as e:
            raise RuntimeError(f"cannot scan {url}: {e}") from e
        with self._remote_lock:
            spec.sources.append(source)
            self._remote_cache[spec.name][source.alias] = {
                **_cache_entry(source), "scanned_at": time.time(), "models": models,
            }
            sources_mod.save(spec.ckpt_root, spec.sources)
        logger.info("Train server added: %s = %s (%d checkpoints)",
                    source.alias, url, len(models))
        return {"status": "ok", "alias": source.alias, "models": len(models)}

    def handle_remove_source(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Forget a train server.  Already-synced models are kept.

        The local mirror under ``<ckpt_root>/<alias>/`` is left alone:
        those models stay listed and deployable, they just cannot be
        resynced until the server is added back.
        """
        spec = self._spec(request)
        alias = request["host"]
        source = spec.source(alias)          # KeyError if unknown
        in_flight = [j for j in self._sync.jobs()
                     if j["backend"] == spec.name and j["host"] == alias
                     and j["state"] in ("queued", "running")]
        if in_flight:
            raise RuntimeError(
                f"{alias} has {len(in_flight)} sync job(s) in flight; "
                "cancel them first")
        kept = sum(1 for m in self._stores[spec.name].scan() if m.host == alias)
        with self._remote_lock:
            spec.sources.remove(source)
            self._remote_cache[spec.name].pop(alias, None)
            sources_mod.save(spec.ckpt_root, spec.sources)
        logger.info("Train server removed: %s (%d local models kept)", alias, kept)
        return {"status": "ok", "orphaned_local": kept}

    def handle_sync(self, request: Dict[str, Any]) -> Dict[str, Any]:
        spec = self._spec(request)
        source = spec.source(request["host"])
        path = request["path"]
        ports = self._registry.ports_of(spec.name, source.alias, path)
        if ports:
            raise RuntimeError(
                f"model is deployed on {', '.join(f':{p}' for p in ports)}; "
                "stop the instance before resyncing")
        size = remote.du_step(source, path)
        free = self._stores[spec.name].disk_free()["free"]
        if size > free - self._disk_reserve:
            raise RuntimeError(
                f"insufficient disk: need {size / 1e9:.1f}G, "
                f"free {free / 1e9:.1f}G (reserve {self._disk_reserve / 1e9:.0f}G)"
            )
        job = self._sync.submit(spec, source, path, size)
        return {"status": "ok", "job_id": job.id, "size": size}

    def handle_cancel_sync(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self._sync.cancel(int(request["job_id"]))
        return {"status": "ok"}

    def handle_refresh_metadata(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Pull only a checkpoint's small deployment metadata directory."""
        spec = self._spec(request)
        source = spec.source(request["host"])
        path = request["path"]
        store = self._stores[spec.name]
        step_dir = store.step_dir(source.alias, path)
        if not step_dir.is_dir() or store.read_sidecar(step_dir) is None:
            raise RuntimeError("metadata refresh requires a complete local model")
        ports = self._registry.ports_of(spec.name, source.alias, path)
        if ports:
            raise RuntimeError(
                f"model is deployed on {', '.join(f':{p}' for p in ports)}; "
                "stop the instance before refreshing metadata"
            )
        job = self._sync.submit_metadata(spec, source, path)
        return {"status": "ok", "job_id": job.id}

    def handle_deploy(self, request: Dict[str, Any]) -> Dict[str, Any]:
        spec = self._spec(request)
        host, path = request["host"], request["path"]
        store = self._stores[spec.name]
        step_dir = store.step_dir(host, path)
        if not step_dir.is_dir():
            raise FileNotFoundError(f"no such local model: {host}/{path}")
        if self._sync.is_syncing(spec.name, host, path):
            raise RuntimeError("model is still syncing")
        if store.read_sidecar(step_dir) is None:
            raise RuntimeError("model is incomplete (no sync marker); resync it first")
        _, metadata_error = store.inspect_deployment(step_dir)
        if metadata_error:
            raise RuntimeError(f"invalid deployment metadata: {metadata_error}")
        policy_config = request.get("policy_config") or None
        if is_legacy_step_dir(step_dir) and not policy_config:
            raise RuntimeError(
                "legacy checkpoint (no saved metadata): policy_config is required")
        memory_gb = request.get("memory_gb")
        instance = self._registry.deploy(
            spec, host, path, step_dir,
            port=request.get("port"), gpu=request.get("gpu"),
            memory_gb=float(memory_gb) if memory_gb else None,
            policy_config=policy_config,
            replace=bool(request.get("replace")),
        )
        return {"status": "ok", "port": instance.port, "gpu": instance.gpu}

    def handle_stop_instance(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self._registry.stop(int(request["port"]))
        return {"status": "ok"}

    def handle_delete_local(self, request: Dict[str, Any]) -> Dict[str, Any]:
        spec = self._spec(request)
        host, path = request["host"], request["path"]
        ports = self._registry.ports_of(spec.name, host, path)
        if ports:
            raise RuntimeError(
                f"model is deployed on {', '.join(f':{p}' for p in ports)}; "
                "stop the instance first")
        if self._sync.is_syncing(spec.name, host, path):
            raise RuntimeError("model is syncing; cancel the job first")
        self._stores[spec.name].delete(host, path)
        return {"status": "ok"}

    def handle_get_log(self, request: Dict[str, Any]) -> Dict[str, Any]:
        target = request.get("target", "manager")
        lines = int(request.get("lines", 200))
        if target == "manager":
            from robot_bridge.utils.logging import get_recent_logs
            return {"status": "ok", "lines": get_recent_logs(lines)}
        if target == "policy":
            port = request.get("port")
            if port is None:
                raise ValueError("get_log target=policy needs a port")
            return {"status": "ok", "lines": self._registry.get(int(port)).get_log(lines)}
        return {"status": "error", "message": f"no such log target: {target}"}

    def shutdown(self):
        self._registry.shutdown()


class ManagerServer:
    """HTTP page + JSON WebSocket on one port (same plumbing as ControlServer)."""

    def __init__(self, manager: PolicyManager, host: str = "0.0.0.0", port: int = 8100):
        self._manager = manager
        self._host = host
        self._port = port
        self._server = None
        self._thread: Optional[threading.Thread] = None

    def _ws_handler(self, conn):
        logger.info("Manager client connected: %s", conn.remote_address)
        try:
            while True:
                raw = conn.recv()
                request = None
                try:
                    request = json.loads(raw)
                    response = self._manager.handle(request)
                except Exception as e:  # bad request must not kill the connection
                    logger.exception("Manager request failed")
                    response = {"status": "error", "message": str(e)}
                if isinstance(request, dict) and "id" in request:
                    response["id"] = request["id"]
                conn.send(json.dumps(response))
        except Exception as e:
            logger.info("Manager client disconnected: %s", e)

    def _process_request(self, conn, request):
        if "websocket" in request.headers.get("Upgrade", "").lower():
            return None  # continue the WebSocket handshake
        import http
        path = request.path.split("?")[0]
        if path in ("/", "/index.html"):
            page = _STATIC_DIR / "manager.html"
            resp = conn.respond(http.HTTPStatus.OK, page.read_text(encoding="utf-8"))
            del resp.headers["Content-Type"]
            resp.headers["Content-Type"] = "text/html; charset=utf-8"
            return resp
        return conn.respond(http.HTTPStatus.NOT_FOUND, "not found\n")

    def start(self):
        import websockets.sync.server

        self._server = websockets.sync.server.serve(
            self._ws_handler,
            self._host,
            self._port,
            compression=None,
            process_request=self._process_request,
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="manager-server", daemon=True
        )
        self._thread.start()
        logger.info(
            "Policy Manager UI: http://%s:%d/",
            self._host if self._host != "0.0.0.0" else "<this-host>",
            self._port,
        )

    def serve_forever(self):
        self.start()
        self._thread.join()

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server = None
