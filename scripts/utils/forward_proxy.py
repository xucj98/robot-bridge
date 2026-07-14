#!/usr/bin/env python3
"""Expose a local HTTP proxy to a remote host through an SSH reverse tunnel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


REMOTE_CONFIG_SCRIPT = r"""
set -eu

action=$1
proxy_url=${2:-}
begin_marker='# >>> robot-bridge forward_proxy >>>'
end_marker='# <<< robot-bridge forward_proxy <<<'

update_file() {
    file=$1

    if [ "$action" = off ] && [ ! -e "$file" ]; then
        return
    fi

    tmp=$(mktemp "${TMPDIR:-/tmp}/forward_proxy.XXXXXX")
    trap 'rm -f "$tmp"' EXIT HUP INT TERM

    if [ -e "$file" ]; then
        awk -v begin="$begin_marker" -v end="$end_marker" '
            $0 == begin { managed = 1; next }
            $0 == end { managed = 0; next }
            !managed { print }
        ' "$file" >"$tmp"
    else
        : >"$tmp"
    fi

    if [ "$action" = on ]; then
        {
            printf '%s\n' "$begin_marker"
            printf '%s\n' '# Managed by scripts/utils/forward_proxy.py.'
            printf "export http_proxy='%s'\n" "$proxy_url"
            printf "export https_proxy='%s'\n" "$proxy_url"
            printf "export all_proxy='%s'\n" "$proxy_url"
            printf "export HTTP_PROXY='%s'\n" "$proxy_url"
            printf "export HTTPS_PROXY='%s'\n" "$proxy_url"
            printf "export ALL_PROXY='%s'\n" "$proxy_url"
            printf '%s\n' "$end_marker"
        } >>"$tmp"
    fi

    if [ -e "$file" ]; then
        cat "$tmp" >"$file"
    else
        umask 077
        cat "$tmp" >"$file"
    fi
    rm -f "$tmp"
    trap - EXIT HUP INT TERM
}

case "$action" in
    on|off) ;;
    *) printf 'Invalid action: %s\n' "$action" >&2; exit 2 ;;
esac

update_file "$HOME/.bashrc"
update_file "$HOME/.profile"
printf 'Proxy environment variables %s in ~/.bashrc and ~/.profile.\n' \
    "$(if [ "$action" = on ]; then printf updated; else printf removed; fi)"
"""

HOST_PATTERN = re.compile(r"^[A-Za-z0-9_.:%@+\[\]-]+$")
PROXY_HOST_PATTERN = re.compile(r"^[A-Za-z0-9_.:%-]+$")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProxyEndpoint:
    host: str
    port: int

    @property
    def ssh_host(self) -> str:
        """Format the forwarding target for OpenSSH, including IPv6 brackets."""
        return f"[{self.host}]" if ":" in self.host else self.host


def port_number(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def proxy_endpoint(value: str) -> ProxyEndpoint:
    value = value.strip()
    if "://" in value:
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError as exc:
            raise argparse.ArgumentTypeError("proxy URL contains an invalid port") from exc
        if parsed.scheme.lower() != "http" or not parsed.hostname:
            raise argparse.ArgumentTypeError("proxy URL must use the http scheme")
        if parsed.username is not None or parsed.password is not None:
            raise argparse.ArgumentTypeError("authenticated proxy URLs are not supported")
        if parsed.query or parsed.fragment or parsed.path not in ("", "/"):
            raise argparse.ArgumentTypeError("proxy URL must contain only a host and port")
        host = parsed.hostname
        port = port or 80
        raw_port = str(port)
    elif value.startswith("["):
        match = re.fullmatch(r"\[([^]]+)]:(\d+)", value)
        if not match:
            raise argparse.ArgumentTypeError("expected [IPv6-address]:port")
        host, raw_port = match.groups()
    else:
        host, separator, raw_port = value.rpartition(":")
        if not separator or not host or not raw_port:
            raise argparse.ArgumentTypeError("expected host:port")

    if not PROXY_HOST_PATTERN.fullmatch(host):
        raise argparse.ArgumentTypeError("proxy host contains unsupported characters")
    return ProxyEndpoint(host=host, port=port_number(raw_port))


def proxy_endpoint_from_environment() -> ProxyEndpoint | None:
    value = os.environ.get("http_proxy")
    if not value:
        return None
    try:
        return proxy_endpoint(value)
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError(f"invalid http_proxy value: {exc}") from exc


def validate_ssh_host(value: str) -> str:
    if not value or value.startswith("-") or not HOST_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "SSH host must be a host, user@host, or an alias without whitespace"
        )
    return value


def state_directory() -> Path:
    directory = PROJECT_ROOT / "tmp" / "forward_proxy"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    return directory


def state_paths(ssh_host: str) -> tuple[Path, Path]:
    host_id = hashlib.sha256(ssh_host.encode()).hexdigest()[:16]
    directory = state_directory()
    return directory / f"{host_id}.sock", directory / f"{host_id}.json"


def load_state(path: Path) -> dict[str, object] | None:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return state if isinstance(state, dict) else None


def save_state(path: Path, state: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.chmod(0o600)
    temporary.replace(path)


def control_is_running(ssh: str, control_path: Path, ssh_host: str) -> bool:
    if not control_path.exists():
        return False
    result = subprocess.run(
        [ssh, "-S", str(control_path), "-O", "check", ssh_host],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def stop_tunnel(ssh: str, control_path: Path, ssh_host: str) -> None:
    if control_is_running(ssh, control_path, ssh_host):
        subprocess.run(
            [ssh, "-S", str(control_path), "-O", "exit", ssh_host],
            check=True,
        )
    control_path.unlink(missing_ok=True)


def start_tunnel(
    ssh: str,
    control_path: Path,
    ssh_host: str,
    local_proxy: ProxyEndpoint,
    remote_port: int,
) -> None:
    control_path.unlink(missing_ok=True)
    reverse_forward = (
        f"127.0.0.1:{remote_port}:{local_proxy.ssh_host}:{local_proxy.port}"
    )
    subprocess.run(
        [
            ssh,
            "-M",
            "-S",
            str(control_path),
            "-f",
            "-N",
            "-T",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-R",
            reverse_forward,
            ssh_host,
        ],
        check=True,
    )


def update_remote_config(
    ssh: str,
    control_path: Path,
    ssh_host: str,
    action: str,
    proxy_url: str = "",
) -> None:
    command = f"sh -s -- {shlex.quote(action)} {shlex.quote(proxy_url)}"
    ssh_command = [ssh]
    if control_is_running(ssh, control_path, ssh_host):
        ssh_command.extend(["-S", str(control_path)])
    ssh_command.extend([ssh_host, command])
    subprocess.run(ssh_command, input=REMOTE_CONFIG_SCRIPT, text=True, check=True)


def enable_proxy(
    ssh: str,
    ssh_host: str,
    local_proxy: ProxyEndpoint,
    remote_port: int,
) -> None:
    control_path, state_path = state_paths(ssh_host)
    desired_state: dict[str, object] = {
        "version": 1,
        "ssh_host": ssh_host,
        "local_proxy": f"{local_proxy.host}:{local_proxy.port}",
        "remote_port": remote_port,
    }
    current_state = load_state(state_path)
    running = control_is_running(ssh, control_path, ssh_host)

    if running and current_state != desired_state:
        print("Replacing the existing proxy tunnel because its settings changed ...")
        stop_tunnel(ssh, control_path, ssh_host)
        running = False

    if not running:
        print(
            f"Opening reverse tunnel: {ssh_host} 127.0.0.1:{remote_port} "
            f"-> local {local_proxy.host}:{local_proxy.port} ...",
            flush=True,
        )
        start_tunnel(ssh, control_path, ssh_host, local_proxy, remote_port)

    proxy_url = f"http://127.0.0.1:{remote_port}"
    try:
        update_remote_config(ssh, control_path, ssh_host, "on", proxy_url)
    except Exception:
        if not running:
            stop_tunnel(ssh, control_path, ssh_host)
        raise

    save_state(state_path, desired_state)
    status = "already active" if running else "enabled"
    print(f"Remote proxy {status}: {proxy_url}")
    print("Open a new remote login shell, or source ~/.bashrc, to use it.")


def disable_proxy(
    ssh: str,
    ssh_host: str,
    *,
    control_path: Path | None = None,
    state_path: Path | None = None,
) -> None:
    if control_path is None or state_path is None:
        control_path, state_path = state_paths(ssh_host)
    config_error: Exception | None = None
    tunnel_error: Exception | None = None

    try:
        update_remote_config(ssh, control_path, ssh_host, "off")
    except Exception as exc:
        config_error = exc

    try:
        stop_tunnel(ssh, control_path, ssh_host)
    except Exception as exc:
        tunnel_error = exc

    if config_error is None and tunnel_error is None:
        state_path.unlink(missing_ok=True)

    if config_error is not None:
        raise config_error
    if tunnel_error is not None:
        raise tunnel_error
    print(f"Remote proxy disabled for {ssh_host}.")
    print("Open a new remote login shell, or unset the proxy variables in this shell.")


def disable_all_proxies(ssh: str) -> bool:
    state_files = sorted(state_directory().glob("*.json"))
    if not state_files:
        print("No managed proxy tunnels found.")
        return True

    disabled = 0
    failures: list[tuple[str, str]] = []

    for state_path in state_files:
        state = load_state(state_path)
        ssh_host = state.get("ssh_host") if state is not None else None
        if not isinstance(ssh_host, str) or not ssh_host:
            failures.append((state_path.name, "invalid state file"))
            continue

        try:
            validate_ssh_host(ssh_host)
        except argparse.ArgumentTypeError as exc:
            failures.append((state_path.name, str(exc)))
            continue

        print(f"Disabling remote proxy for {ssh_host} ...", flush=True)
        try:
            disable_proxy(
                ssh,
                ssh_host,
                control_path=state_path.with_suffix(".sock"),
                state_path=state_path,
            )
        except subprocess.CalledProcessError as exc:
            failures.append((ssh_host, f"SSH command exited with code {exc.returncode}"))
        except OSError as exc:
            failures.append((ssh_host, str(exc)))
        else:
            disabled += 1

    if failures:
        print(
            f"Disabled {disabled} proxy tunnel(s); {len(failures)} failed:",
            file=sys.stderr,
        )
        for ssh_host, reason in failures:
            print(f"  {ssh_host}: {reason}", file=sys.stderr)
        return False

    print(f"All {disabled} managed proxy tunnel(s) have been disabled.")
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Let a remote SSH host use a local HTTP proxy through a managed reverse tunnel."
        )
    )
    parser.add_argument(
        "ssh_host",
        type=validate_ssh_host,
        help="SSH host, alias, user@host, or 'all' with action 'off'",
    )
    parser.add_argument("action", choices=("on", "off"), help="enable or disable forwarding")
    parser.add_argument(
        "--local-proxy",
        type=proxy_endpoint,
        metavar="HOST:PORT",
        help="local proxy endpoint (defaults to the http_proxy environment variable)",
    )
    parser.add_argument(
        "--remote-port",
        type=port_number,
        help="remote loopback port (defaults to the local proxy port)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.ssh_host == "all" and args.action != "off":
        parser.error("the 'all' target is only valid with action 'off'")

    local_proxy = args.local_proxy
    if args.action == "on" and local_proxy is None:
        try:
            local_proxy = proxy_endpoint_from_environment()
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        if local_proxy is None:
            parser.error("'on' requires --local-proxy or the http_proxy environment variable")

    ssh = shutil.which("ssh")
    if ssh is None:
        parser.error("OpenSSH client 'ssh' was not found in PATH")

    try:
        if args.ssh_host == "all":
            return 0 if disable_all_proxies(ssh) else 1
        if args.action == "on":
            remote_port = args.remote_port or local_proxy.port
            enable_proxy(ssh, args.ssh_host, local_proxy, remote_port)
        else:
            disable_proxy(ssh, args.ssh_host)
    except subprocess.CalledProcessError as exc:
        print(f"forward_proxy: SSH command failed with exit code {exc.returncode}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"forward_proxy: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
