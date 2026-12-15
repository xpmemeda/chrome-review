#!/usr/bin/env python3

import hashlib
import http.client
import io
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from mcp_server import AgentSession, HostConfig, RemoteFleet, TransferManager, TunnelResponse
from rendezvous import Rendezvous
from reverse_agent import AgentState, Dispatcher, Request


class LocalAgentSession(AgentSession):
    """Calls the reverse agent's Dispatcher in-process instead of the rendezvous."""

    def __init__(self, host: HostConfig, dispatcher: Dispatcher):
        super().__init__(host, None)
        self.dispatcher = dispatcher

    def request(self, method, path, *, data=None, headers=None, timeout=300):
        url = urlparse(path)
        response = self.dispatcher.handle(
            Request(
                method,
                url.path,
                parse_qs(url.query),
                {k.lower(): v for k, v in (headers or {}).items()},
                data or b"",
            )
        )
        message = http.client.HTTPMessage()
        for key, value in response.headers.items():
            message[key] = value
        if response.status >= 400:
            raise urllib.error.HTTPError(path, response.status, "error", message, io.BytesIO(response.body))
        return TunnelResponse(response.status, message, response.body)


class LocalFleet(RemoteFleet):
    def __init__(self, root: Path, dispatcher: Dispatcher):
        super().__init__(Rendezvous())
        self.cfg = HostConfig(name="test", root=str(root))
        self.dispatcher = dispatcher

    def host(self, name):
        if name != "test":
            raise ValueError(f"unknown host {name!r}")
        return self.cfg

    def session(self, name):
        return LocalAgentSession(self.host(name), self.dispatcher)


class AsyncTransferTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.remote_root = self.base / "remote"
        self.local_root = self.base / "local"
        self.remote_root.mkdir()
        self.local_root.mkdir()
        dispatcher = Dispatcher(AgentState([self.remote_root], self.base / "agent-state", None))
        self.manager = TransferManager(LocalFleet(self.remote_root, dispatcher))
        self.manager.state_dir = self.base / "transfer-state"
        self.manager.state_dir.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def wait(self, transfer_ref: str) -> dict:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = self.manager.status(transfer_ref)
            if state["state"] not in {"queued", "running"}:
                return state
            time.sleep(0.01)
        self.fail(f"transfer did not finish: {transfer_ref}")

    def test_download_and_upload_resume_then_verify_and_rename(self):
        data = (b"transfer-block-" * 8192) + b"tail"
        expected = hashlib.sha256(data).hexdigest()

        remote_source = self.remote_root / "source.bin"
        remote_source.write_bytes(data)
        local_destination = self.local_root / "download.bin"
        local_partial = Path(str(local_destination) + ".partial")
        local_partial.write_bytes(data[:12345])
        started = self.manager.start_download(
            "test", str(remote_source), str(local_destination), expected, False
        )
        finished = self.wait(started["transfer_ref"])
        self.assertEqual(finished["state"], "completed", finished)
        self.assertTrue(finished["resumed"])
        self.assertTrue(finished["verified_sha256"])
        self.assertEqual(local_destination.read_bytes(), data)
        self.assertFalse(local_partial.exists())

        local_source = self.local_root / "upload.bin"
        local_source.write_bytes(data)
        remote_destination = self.remote_root / "destination.bin"
        remote_partial = Path(str(remote_destination) + ".partial")
        remote_partial.write_bytes(data[:23456])
        started = self.manager.start_upload(
            "test", str(local_source), str(remote_destination), expected, False
        )
        finished = self.wait(started["transfer_ref"])
        self.assertEqual(finished["state"], "completed", finished)
        self.assertTrue(finished["resumed"])
        self.assertTrue(finished["verified_sha256"])
        self.assertEqual(remote_destination.read_bytes(), data)
        self.assertFalse(remote_partial.exists())


if __name__ == "__main__":
    unittest.main()
