#!/usr/bin/env python3
"""Expose reverse-connected remote machines through one local MCP server."""

from __future__ import annotations

import argparse
import functools
import hashlib
import hmac
import http.client
import io
import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import anyio
from mcp.server.fastmcp import FastMCP

from rendezvous import Rendezvous


JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
TRANSFER_CHUNK_BYTES = 8 * 1024 * 1024
TRANSFER_REQUEST_TIMEOUT = 120
TRANSFER_METADATA_TIMEOUT = 3600
# Tools block on remote I/O; each runs in a worker thread, up to this many at once.
TOOL_THREADS = 256


@dataclass(frozen=True)
class HostConfig:
    name: str
    root: str


class TunnelResponse(io.BytesIO):
    """File-like response for a request relayed through the rendezvous."""

    def __init__(self, status: int, headers: http.client.HTTPMessage, body: bytes):
        super().__init__(body)
        self.status = status
        self.headers = headers


class AgentSession:
    """Talks to reverse_agent.py's HTTP API through the rendezvous."""

    def __init__(self, host: HostConfig, rendezvous: Rendezvous):
        self.host = host
        self.rendezvous = rendezvous

    def request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 300,
    ):
        """Return a file-like response; raise HTTPError for status >= 400."""
        status, raw_headers, body = self.rendezvous.request(
            self.host.name,
            method,
            path,
            headers=headers,
            body=data or b"",
            timeout=timeout,
        )
        message = http.client.HTTPMessage()
        for key, value in raw_headers.items():
            message[key] = value
        if status >= 400:
            raise urllib.error.HTTPError(
                f"agent://{self.host.name}{path}",
                status,
                f"agent {self.host.name!r} returned HTTP {status}",
                message,
                io.BytesIO(body),
            )
        return TunnelResponse(status, message, body)

    def json_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float = 300,
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"} if data is not None else None
        with self.request(method, path, data=data, headers=headers, timeout=timeout) as response:
            value = json.load(response)
        if not isinstance(value, dict):
            raise ValueError(f"agent {self.host.name!r}: response must be a JSON object")
        return value

    @staticmethod
    def _failed_process(exc: Exception) -> subprocess.CompletedProcess[bytes]:
        if isinstance(exc, urllib.error.HTTPError):
            stderr = f"HTTP {exc.code}: ".encode() + exc.read()
            return subprocess.CompletedProcess([], 1, b"", stderr)
        return subprocess.CompletedProcess([], 255, b"", str(exc).encode())

    def health(self) -> dict[str, Any]:
        return self.json_request("GET", "/v1/health", timeout=30)

    def run(
        self,
        command: str,
        *,
        cwd: str,
        timeout: float | None = 300,
        network: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        timeout = 300 if timeout is None else timeout
        payload = {
            "command": command,
            "cwd": cwd,
            "timeout": timeout,
            "network": network,
        }
        try:
            value = self.json_request(
                "POST", "/v1/exec", payload, timeout=timeout + 30
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 408:
                try:
                    value = json.loads(exc.read())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    value = {}
                raise subprocess.TimeoutExpired(
                    command,
                    timeout,
                    output=str(value.get("stdout", "")).encode(),
                    stderr=str(value.get("stderr", "")).encode(),
                ) from None
            return self._failed_process(exc)
        except (OSError, ValueError) as exc:
            return self._failed_process(exc)
        return subprocess.CompletedProcess(
            [],
            int(value.get("exit_code", 1)),
            str(value.get("stdout", "")).encode(),
            str(value.get("stderr", "")).encode(),
        )

    def start_job(
        self,
        command: str,
        *,
        cwd: str,
        network: bool = False,
    ) -> dict[str, Any]:
        return self.json_request(
            "POST",
            "/v1/jobs",
            {"command": command, "cwd": cwd, "network": network},
            timeout=30,
        )

    def job_info(self, job_id: str) -> dict[str, Any]:
        return self.json_request("GET", f"/v1/jobs/{job_id}", timeout=30)

    def job_logs(self, job_id: str, offset: int, limit: int) -> dict[str, Any]:
        query = urllib.parse.urlencode({"offset": offset, "limit": limit})
        return self.json_request(
            "GET", f"/v1/jobs/{job_id}/logs?{query}", timeout=30
        )

    def stop_job(self, job_id: str) -> dict[str, Any]:
        return self.json_request(
            "POST", f"/v1/jobs/{job_id}/stop", {}, timeout=30
        )

    def file_info(self, remote_path: str, hash_length: int | None = None) -> dict[str, Any]:
        query = urllib.parse.urlencode(
            {
                "path": remote_path,
                **({"hash_length": hash_length} if hash_length is not None else {}),
            }
        )
        return self.json_request(
            "GET", f"/v1/files/info?{query}", timeout=TRANSFER_METADATA_TIMEOUT
        )

    def download_chunk(self, remote_path: str, offset: int, limit: int) -> bytes:
        query = urllib.parse.urlencode(
            {"path": remote_path, "offset": offset, "limit": limit}
        )
        with self.request(
            "GET",
            f"/v1/files?{query}",
            timeout=TRANSFER_REQUEST_TIMEOUT,
        ) as response:
            return response.read()

    def upload_chunk(self, remote_path: str, offset: int, data: bytes) -> dict[str, Any]:
        query = urllib.parse.urlencode({"path": remote_path, "offset": offset})
        digest = hashlib.sha256(data).hexdigest()
        with self.request(
            "PUT",
            f"/v1/files/chunk?{query}",
            data=data,
            headers={"X-Content-SHA256": digest},
            timeout=TRANSFER_REQUEST_TIMEOUT,
        ) as response:
            value = json.load(response)
        if not isinstance(value, dict):
            raise ValueError(f"agent {self.host.name!r}: response must be a JSON object")
        return value

    def finalize_upload(
        self,
        partial_path: str,
        remote_path: str,
        size: int,
        sha256: str,
        overwrite: bool,
    ) -> dict[str, Any]:
        return self.json_request(
            "POST",
            "/v1/files/finalize",
            {
                "partial_path": partial_path,
                "path": remote_path,
                "size": size,
                "sha256": sha256,
                "overwrite": overwrite,
            },
            timeout=TRANSFER_METADATA_TIMEOUT,
        )


class RemoteFleet:
    """Reverse agents registered with the rendezvous."""

    def __init__(self, rendezvous: Rendezvous):
        self.rendezvous = rendezvous

    @staticmethod
    def _host_of(device: dict[str, Any]) -> HostConfig:
        roots = device.get("roots") or ["/"]
        return HostConfig(name=device["name"], root=roots[0])

    def host(self, name: str) -> HostConfig:
        device = self.rendezvous.device(name)
        if device is not None:
            return self._host_of(device)
        known = [item["name"] for item in self.rendezvous.list_devices()]
        raise ValueError(f"unknown host {name!r}; known: {', '.join(known)}")

    def session(self, name: str) -> AgentSession:
        return AgentSession(self.host(name), self.rendezvous)

    def run(
        self,
        name: str,
        command: str,
        cwd: str | None = None,
        timeout: float | None = 300,
        network: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        session = self.session(name)
        return session.run(
            command,
            cwd=cwd or session.host.root,
            timeout=timeout,
            network=network,
        )

    def validate_transfer_path(self, host: HostConfig, value: str) -> PurePosixPath | PureWindowsPath:
        path_type = PureWindowsPath if PureWindowsPath(host.root).is_absolute() else PurePosixPath
        path = path_type(value)
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("remote path must be absolute and cannot contain '..'")
        root = path_type(host.root)
        if path != root and root not in path.parents:
            raise ValueError(f"remote path is outside root: {path}")
        return path


def decoded(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def result_of(proc: subprocess.CompletedProcess[bytes], elapsed: float | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "exit_code": proc.returncode,
        "stdout": decoded(proc.stdout),
        "stderr": decoded(proc.stderr),
    }
    if elapsed is not None:
        result["duration_seconds"] = round(elapsed, 3)
    return result


def parse_job_ref(fleet: RemoteFleet, job_ref: str) -> tuple[HostConfig, str]:
    try:
        host_name, job_id = job_ref.split(":", 1)
    except ValueError as exc:
        raise ValueError("job_ref must have the form host:job_id") from exc
    host = fleet.host(host_name)
    if not JOB_ID_RE.fullmatch(job_id):
        raise ValueError("invalid job_ref")
    return host, job_id


def sha256_path(path: Path, limit: int | None = None) -> str:
    digest = hashlib.sha256()
    remaining = limit
    with path.open("rb") as stream:
        while remaining is None or remaining > 0:
            read_size = TRANSFER_CHUNK_BYTES
            if remaining is not None:
                read_size = min(read_size, remaining)
            chunk = stream.read(read_size)
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    if remaining not in (None, 0):
        raise ValueError(f"file ended before {limit} bytes: {path}")
    return digest.hexdigest()


class TransferManager:
    def __init__(self, fleet: RemoteFleet):
        self.fleet = fleet
        self.state_dir = Path(
            os.environ.get(
                "REMOTE_FLEET_TRANSFER_STATE_DIR",
                "~/.local/state/remote-fleet/transfers",
            )
        ).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.states: dict[str, dict[str, Any]] = {}
        self.cancel_events: dict[str, threading.Event] = {}
        self.active_targets: dict[str, str] = {}

    def _state_path(self, transfer_id: str) -> Path:
        return self.state_dir / f"{transfer_id}.json"

    def _save(self, transfer_id: str) -> None:
        with self.lock:
            payload = dict(self.states[transfer_id])
        path = self._state_path(transfer_id)
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)

    def _update(self, transfer_id: str, **fields: Any) -> None:
        with self.lock:
            self.states[transfer_id].update(fields)
            self.states[transfer_id]["updated_at"] = time.time()
        self._save(transfer_id)

    def _new(
        self,
        host: str,
        direction: str,
        source: str,
        destination: str,
        partial_path: str,
        expected_sha256: str | None,
        overwrite: bool,
        target_key: str,
    ) -> tuple[str, threading.Event]:
        transfer_id = uuid.uuid4().hex
        event = threading.Event()
        now = time.time()
        state = {
            "transfer_ref": f"{host}:{transfer_id}",
            "host": host,
            "direction": direction,
            "state": "queued",
            "source": source,
            "destination": destination,
            "partial_path": partial_path,
            "bytes_transferred": 0,
            "total_bytes": None,
            "sha256": None,
            "expected_sha256": expected_sha256,
            "overwrite": overwrite,
            "started_at": now,
            "updated_at": now,
        }
        with self.lock:
            active = self.active_targets.get(target_key)
            if active is not None:
                raise ValueError(
                    "another transfer is already writing this destination: "
                    f"{host}:{active}"
                )
            self.states[transfer_id] = state
            self.cancel_events[transfer_id] = event
            self.active_targets[target_key] = transfer_id
        try:
            self._save(transfer_id)
        except Exception:
            with self.lock:
                self.states.pop(transfer_id, None)
                self.cancel_events.pop(transfer_id, None)
                if self.active_targets.get(target_key) == transfer_id:
                    del self.active_targets[target_key]
            raise
        return transfer_id, event

    def _start(self, transfer_id: str, target_key: str, worker) -> None:
        def run() -> None:
            try:
                self._update(transfer_id, state="running")
                worker()
            except InterruptedError as exc:
                self._update(transfer_id, state="cancelled", error=str(exc))
            except Exception as exc:
                self._update(
                    transfer_id,
                    state="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            finally:
                with self.lock:
                    if self.active_targets.get(target_key) == transfer_id:
                        del self.active_targets[target_key]
                    self.cancel_events.pop(transfer_id, None)

        threading.Thread(
            target=run,
            name=f"remote-fleet-transfer-{transfer_id[:8]}",
            daemon=True,
        ).start()

    @staticmethod
    def _validate_sha256(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", normalized):
            raise ValueError("expected_sha256 must contain 64 hexadecimal characters")
        return normalized

    def start_download(
        self,
        host_name: str,
        remote_path: str,
        local_path: str,
        expected_sha256: str | None,
        overwrite: bool,
    ) -> dict[str, Any]:
        host = self.fleet.host(host_name)
        remote = str(self.fleet.validate_transfer_path(host, remote_path))
        destination = Path(local_path).expanduser().resolve()
        partial = Path(str(destination) + ".partial")
        expected = self._validate_sha256(expected_sha256)
        target_key = f"download:{destination}"
        transfer_id, event = self._new(
            host_name,
            "download",
            remote,
            str(destination),
            str(partial),
            expected,
            overwrite,
            target_key,
        )

        def worker() -> None:
            session = self.fleet.session(host_name)
            info = session.file_info(remote)
            if not info.get("exists"):
                raise FileNotFoundError(remote)
            total = int(info["size"])
            remote_sha = str(info["sha256"]).lower()
            if expected and not hmac.compare_digest(expected, remote_sha):
                raise ValueError("remote SHA-256 does not match expected_sha256")
            self._update(transfer_id, total_bytes=total, sha256=remote_sha)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if destination.is_file() and destination.stat().st_size == total and hmac.compare_digest(
                    sha256_path(destination), remote_sha
                ):
                    self._update(
                        transfer_id,
                        state="completed",
                        bytes_transferred=total,
                        reused=True,
                    )
                    return
                if not overwrite:
                    raise FileExistsError(f"destination already exists: {destination}")
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > total:
                raise ValueError("partial download is larger than the remote file")
            if offset:
                prefix = session.file_info(remote, offset)
                if not hmac.compare_digest(sha256_path(partial), str(prefix["sha256"])):
                    raise ValueError("existing .partial content does not match remote prefix")
            self._update(transfer_id, bytes_transferred=offset, resumed=bool(offset))
            with partial.open("ab") as stream:
                while offset < total:
                    if event.is_set():
                        raise InterruptedError("transfer stopped; .partial file was preserved")
                    chunk = session.download_chunk(
                        remote,
                        offset,
                        min(TRANSFER_CHUNK_BYTES, total - offset),
                    )
                    if not chunk:
                        raise EOFError("remote file ended before the advertised size")
                    stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
                    offset += len(chunk)
                    self._update(transfer_id, bytes_transferred=offset)
            actual = sha256_path(partial)
            if partial.stat().st_size != total:
                raise ValueError("download size mismatch")
            if not hmac.compare_digest(actual, remote_sha):
                raise ValueError("download SHA-256 mismatch")
            if destination.exists() and not overwrite:
                raise FileExistsError(f"destination appeared during transfer: {destination}")
            os.replace(partial, destination)
            self._update(
                transfer_id,
                state="completed",
                bytes_transferred=total,
                verified_size=True,
                verified_sha256=True,
            )

        with self.lock:
            result = dict(self.states[transfer_id])
        self._start(transfer_id, target_key, worker)
        return result

    def start_upload(
        self,
        host_name: str,
        local_path: str,
        remote_path: str,
        expected_sha256: str | None,
        overwrite: bool,
    ) -> dict[str, Any]:
        host = self.fleet.host(host_name)
        destination = str(self.fleet.validate_transfer_path(host, remote_path))
        partial = destination + ".partial"
        source = Path(local_path).expanduser().resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"local source is not a file: {source}")
        expected = self._validate_sha256(expected_sha256)
        target_key = f"upload:{host_name}:{destination}"
        transfer_id, event = self._new(
            host_name,
            "upload",
            str(source),
            destination,
            partial,
            expected,
            overwrite,
            target_key,
        )

        def worker() -> None:
            total = source.stat().st_size
            local_sha = sha256_path(source)
            if expected and not hmac.compare_digest(expected, local_sha):
                raise ValueError("local SHA-256 does not match expected_sha256")
            self._update(transfer_id, total_bytes=total, sha256=local_sha)
            session = self.fleet.session(host_name)
            final_info = session.file_info(destination)
            if final_info.get("exists"):
                if int(final_info["size"]) == total and hmac.compare_digest(
                    str(final_info["sha256"]), local_sha
                ):
                    self._update(
                        transfer_id,
                        state="completed",
                        bytes_transferred=total,
                        reused=True,
                    )
                    return
                if not overwrite:
                    raise FileExistsError(f"remote destination already exists: {destination}")
            partial_info = session.file_info(partial)
            offset = int(partial_info["size"]) if partial_info.get("exists") else 0
            if offset > total:
                raise ValueError("remote .partial is larger than the local file")
            if offset and not hmac.compare_digest(
                sha256_path(source, offset), str(partial_info["sha256"])
            ):
                raise ValueError("remote .partial content does not match local prefix")
            self._update(transfer_id, bytes_transferred=offset, resumed=bool(offset))
            with source.open("rb") as stream:
                stream.seek(offset)
                while offset < total:
                    if event.is_set():
                        raise InterruptedError("transfer stopped; remote .partial was preserved")
                    chunk = stream.read(min(TRANSFER_CHUNK_BYTES, total - offset))
                    if not chunk:
                        raise EOFError("local source ended before its initial size")
                    value = session.upload_chunk(partial, offset, chunk)
                    if int(value.get("size", -1)) != offset + len(chunk):
                        raise RuntimeError("agent reported an unexpected partial upload size")
                    offset += len(chunk)
                    self._update(transfer_id, bytes_transferred=offset)
            if source.stat().st_size != total or not hmac.compare_digest(
                sha256_path(source), local_sha
            ):
                raise ValueError("local source changed during upload")
            session.finalize_upload(partial, destination, total, local_sha, overwrite)
            self._update(
                transfer_id,
                state="completed",
                bytes_transferred=total,
                verified_size=True,
                verified_sha256=True,
            )

        with self.lock:
            result = dict(self.states[transfer_id])
        self._start(transfer_id, target_key, worker)
        return result

    def status(self, transfer_ref: str) -> dict[str, Any]:
        host_name, transfer_id = parse_job_ref(self.fleet, transfer_ref)
        with self.lock:
            state = self.states.get(transfer_id)
        restored = state is None
        if state is None:
            path = self._state_path(transfer_id)
            if not path.is_file():
                raise ValueError("unknown transfer_ref")
            state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("host") != host_name.name:
            raise ValueError("transfer_ref host does not match persisted transfer")
        result = dict(state)
        if restored and result.get("state") in {"queued", "running"}:
            result["state"] = "interrupted"
            result["error"] = (
                "the MCP process restarted; call resume_transfer with this "
                "transfer_ref to resume the preserved .partial file"
            )
        total = result.get("total_bytes")
        if isinstance(total, int) and total > 0:
            result["progress"] = round(result["bytes_transferred"] / total, 6)
        return result

    def stop(self, transfer_ref: str) -> dict[str, Any]:
        host, transfer_id = parse_job_ref(self.fleet, transfer_ref)
        with self.lock:
            event = self.cancel_events.get(transfer_id)
            state = self.states.get(transfer_id)
        if event is None or state is None or state.get("host") != host.name:
            raise ValueError("transfer is not active in this MCP process")
        if state.get("state") not in {"queued", "running"}:
            raise ValueError(f"transfer is already {state.get('state')}")
        event.set()
        return {"transfer_ref": transfer_ref, "stop_requested": True}

    def resume(self, transfer_ref: str) -> dict[str, Any]:
        previous = self.status(transfer_ref)
        if previous.get("state") in {"queued", "running"}:
            raise ValueError("transfer is still active")
        direction = previous.get("direction")
        expected = previous.get("expected_sha256")
        overwrite = bool(previous.get("overwrite", False))
        if direction == "download":
            return self.start_download(
                str(previous["host"]),
                str(previous["source"]),
                str(previous["destination"]),
                expected,
                overwrite,
            )
        if direction == "upload":
            return self.start_upload(
                str(previous["host"]),
                str(previous["source"]),
                str(previous["destination"]),
                expected,
                overwrite,
            )
        raise ValueError(f"unsupported persisted transfer direction: {direction!r}")


def create_server(
    host: str = "127.0.0.1",
    port: int = 18766,
) -> tuple[FastMCP, RemoteFleet]:
    fleet = RemoteFleet(Rendezvous())
    transfers = TransferManager(fleet)
    server = FastMCP(
        "remote_fleet",
        host=host,
        port=port,
        stateless_http=True,
        instructions=(
            "统一管理远程机器：主机由目标机器运行 reverse_agent.py 自动注册。"
            "先用 list_hosts/health 确认目标；短命令用 exec，"
            "长任务用 start_job 并保留完整 job_ref。文件传输是异步、可续传任务，"
            "使用 download_file/upload_file 启动后，以 transfer_status 查询。"
            "失败、中止或 MCP 重启后使用 resume_transfer 续传。"
            "文件传输限制在主机的 root 下。"
            "network=true 会注入该机器 agent 启动时 --env 对应的网络代理环境。"
        ),
    )
    limiter: anyio.CapacityLimiter | None = None

    def tool(name: str | None = None):
        """Register a blocking tool so it runs off the event loop.

        FastMCP calls sync tools inline, which would serialise every call.
        """

        def register(fn):
            @functools.wraps(fn)
            async def run_in_thread(*args, **kwargs):
                nonlocal limiter
                if limiter is None:
                    limiter = anyio.CapacityLimiter(TOOL_THREADS)
                return await anyio.to_thread.run_sync(
                    functools.partial(fn, *args, **kwargs), limiter=limiter
                )

            server.tool(name=name)(run_in_thread)
            return fn

        return register

    @tool()
    def list_hosts() -> list[dict[str, Any]]:
        """列出已注册的主机及在线状态，不建立连接。"""
        result = []
        for device in fleet.rendezvous.list_devices():
            result.append(
                {
                    "host": device["name"],
                    "root": fleet._host_of(device).root,
                    "online": device["online"],
                    "hostname": device["hostname"],
                    "pid": device["pid"],
                    "env": device["env"],
                    "last_seen": time.strftime(
                        "%Y-%m-%d %H:%M:%S", time.localtime(device["last_seen"])
                    ),
                }
            )
        return result

    @tool()
    def health(host: str) -> dict[str, Any]:
        """验证远程机器是否可登录，并返回主机名。"""
        session = fleet.session(host)
        try:
            value = session.health()
        except (OSError, ValueError) as exc:
            proc = session._failed_process(exc)
            return {
                "host": host,
                "reachable": False,
                **result_of(proc),
            }
        hostname = str(value.get("hostname", ""))
        return {
            "host": host,
            "reachable": bool(value.get("ok")),
            "exit_code": 0 if value.get("ok") else 1,
            "stdout": hostname + ("\n" if hostname else ""),
            "stderr": "",
        }

    @tool()
    def inspect_host(host: str) -> dict[str, Any]:
        """只读检查主机、GPU、根目录和启动脚本是否存在。"""
        cfg = fleet.host(host)
        start_script = str(PurePosixPath(cfg.root) / "start.sh")
        script = (
            "printf 'hostname='; hostname; "
            "printf 'cwd='; pwd; "
            "printf 'start_script='; test -f " + shlex.quote(start_script) +
            " && echo present || echo missing; "
            "command -v nvidia-smi >/dev/null && "
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true"
        )
        proc = fleet.run(host, script, timeout=45)
        return {"host": host, **result_of(proc)}

    @tool(name="exec")
    def exec_command(
        host: str,
        command: str,
        cwd: str | None = None,
        timeout: int = 300,
        network: bool = False,
    ) -> dict[str, Any]:
        """执行有边界的短命令；timeout 单位为秒，network 控制是否注入代理。"""
        timeout = max(1, min(timeout, 3600))
        started = time.monotonic()
        try:
            proc = fleet.run(host, command, cwd, timeout, network)
            return result_of(proc, time.monotonic() - started)
        except subprocess.TimeoutExpired as exc:
            return {
                "timed_out": True,
                "timeout_seconds": timeout,
                "stdout": decoded(exc.stdout or b""),
                "stderr": decoded(exc.stderr or b""),
            }

    @tool()
    def start_job(
        host: str,
        command: str,
        cwd: str | None = None,
        network: bool = False,
    ) -> dict[str, Any]:
        """在远端启动长任务，返回供 status/logs/stop 使用的完整 job_ref。"""
        session = fleet.session(host)
        value = session.start_job(
            command,
            cwd=cwd or session.host.root,
            network=network,
        )
        job_id = str(value["id"])
        if not JOB_ID_RE.fullmatch(job_id):
            raise ValueError(f"agent returned invalid job id: {job_id!r}")
        return {
            "started": True,
            "job_ref": f"{host}:{job_id}",
            "pid": value.get("pid"),
            "stderr": "",
        }

    @tool()
    def job_status(job_ref: str) -> dict[str, Any]:
        """查询 start_job 返回的任务状态和退出码。"""
        host, job_id = parse_job_ref(fleet, job_ref)
        value = fleet.session(host.name).job_info(job_id)
        running = bool(value.get("running"))
        return {
            "job_ref": job_ref,
            "state": "running" if running else "completed",
            "exit_code": None if running else value.get("exit_code"),
            "stderr": "",
        }

    @tool()
    def job_logs(job_ref: str, offset: int = 0, limit: int = 262144) -> dict[str, Any]:
        """按字节偏移读取任务日志，并返回下一次应使用的 offset。"""
        host, job_id = parse_job_ref(fleet, job_ref)
        offset = max(0, offset)
        limit = max(1, min(limit, 1024 * 1024))
        value = fleet.session(host.name).job_logs(job_id, offset, limit)
        return {
            "job_ref": job_ref,
            "log": str(value.get("log", "")),
            "size": value.get("size", value.get("next_offset", offset)),
            "next_offset": value.get("next_offset", offset),
            "running": value.get("running"),
            "exit_code": value.get("exit_code"),
            "stderr": "",
        }

    @tool()
    def stop_job(job_ref: str) -> dict[str, Any]:
        """终止远端任务的整个进程组。"""
        host, job_id = parse_job_ref(fleet, job_ref)
        value = fleet.session(host.name).stop_job(job_id)
        return {
            "job_ref": job_ref,
            "stopped": not bool(value.get("running")),
            "exit_code": value.get("exit_code"),
            "stdout": "",
            "stderr": "",
        }

    @tool()
    def download_file(
        host: str,
        remote_path: str,
        local_path: str,
        expected_sha256: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """启动无总超时的异步下载；写入 .partial，可续传，校验后原子改名。"""
        return transfers.start_download(
            host,
            remote_path,
            local_path,
            expected_sha256,
            overwrite,
        )

    @tool()
    def upload_file(
        host: str,
        local_path: str,
        remote_path: str,
        expected_sha256: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """启动无总超时的异步上传；写入 .partial，可续传，校验后原子改名。"""
        return transfers.start_upload(
            host,
            local_path,
            remote_path,
            expected_sha256,
            overwrite,
        )

    @tool()
    def transfer_status(transfer_ref: str) -> dict[str, Any]:
        """查询异步上传或下载的进度、校验结果与最终状态。"""
        return transfers.status(transfer_ref)

    @tool()
    def stop_transfer(transfer_ref: str) -> dict[str, Any]:
        """请求停止传输；已写入的 .partial 文件会保留供下次续传。"""
        return transfers.stop(transfer_ref)

    @tool()
    def resume_transfer(transfer_ref: str) -> dict[str, Any]:
        """从原任务保留的 .partial 文件创建续传任务，并返回新的 transfer_ref。"""
        return transfers.resume(transfer_ref)

    return server, fleet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="MCP listen address")
    parser.add_argument("--port", type=int, default=18766, help="MCP listen port")
    parser.add_argument(
        "--rendezvous-host",
        default="::",
        help="agent rendezvous listen address; :: also accepts IPv4",
    )
    parser.add_argument(
        "--rendezvous-port",
        type=int,
        default=18765,
        help="port for reverse_agent.py registrations",
    )
    args = parser.parse_args()
    server, fleet = create_server(host=args.host, port=args.port)
    fleet.rendezvous.serve(args.rendezvous_host, args.rendezvous_port)
    server.run(transport="streamable-http")


if __name__ == "__main__":
    main()
