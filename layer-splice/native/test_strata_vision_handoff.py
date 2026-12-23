"""Unit tests for strata vision handoff (mock loopback upstream, no Strata binary).

    python3 test_strata_vision_handoff.py [path/to/splice-core]
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

IMAGE = {"type": "image_url", "image_url": {"url": "data:x"}}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def _door(core: str, name: str, *extra: str, listen_timeout: float = 30):
    """Run a door and yield its port once it accepts connections."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            core, "serve", "--session", f"{name}-{os.getpid()}", "--listen", f"127.0.0.1:{port}",
            "--in", "drv2a", "--out", "b2drv", "--chans", "drv2a:u32:1x256;b2drv:u32:1x1x64",
            "--strata-chat", *extra,
        ],
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + listen_timeout
        while True:
            assert proc.poll() is None, f"door exited with {proc.returncode} before listening"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < deadline, f"door never listened on port {port}"
                time.sleep(0.02)
        yield port
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@contextlib.contextmanager
def _upstream(handler):
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()


def _chat(port: int, body: bytes, **headers: str):
    return urllib.request.urlopen(
        urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", **headers},
        ),
        timeout=30,
    )


def _user(*content: dict, **extra) -> bytes:
    return json.dumps({"messages": [{"role": "user", "content": list(content)}], **extra}).encode()


def _expect_400(port: int, body: bytes, message: bytes) -> None:
    try:
        _chat(port, body)
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
        assert message in exc.read()
    else:
        raise AssertionError(f"expected 400 with {message!r}")


def test_handoff_preserves_body_and_streams(core: str):
    captured: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_POST(self):
            captured["path"] = self.path
            captured["body"] = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            captured["auth"] = self.headers.get("Authorization")  # must stay unset (no credential relay)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")

    raw = _user(
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,ab"}},
        model="m", stream=True, max_tokens=4,
    )
    with _upstream(Handler) as url, _door(
        core, "vision-handoff", "--engine", "strata", "--metacontroller", "off", "--managed-decode",
        "--strata-vision-url", url,
    ) as port, _chat(port, raw, Authorization="Bearer tok") as resp:
        assert resp.headers.get_content_type() == "text/event-stream"
        assert b"data:" in resp.read()
    assert captured["path"] == "/v1/chat/completions"
    assert captured["body"] == raw
    assert captured["auth"] is None


def test_unconfigured_image_errors(core: str):
    with _door(core, "vision-err") as port:
        _expect_400(port, _user(IMAGE), b"not configured")


def test_truncated_upstream_sse_reports_error(core: str):
    class TruncHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')
            self.close_connection = True

    with (
        _upstream(TruncHandler) as url,
        _door(core, "trunc", "--strata-vision-url", url) as port,
        _chat(port, _user(IMAGE, stream=True)) as resp,
    ):
        payload = resp.read()
    assert b"data: [DONE]" not in payload
    assert b"upstream closed before" in payload


def test_unsupported_video_errors(core: str):
    with _door(core, "vid") as port:
        _expect_400(port, _user({"type": "video_url", "video_url": {"url": "file://x"}}), b"unsupported multimodal")


def main(argv: list[str]) -> int:
    core = argv[1] if len(argv) > 1 else os.environ.get("SPLICE_CORE_BIN", "")
    if not core:
        guess = Path(__file__).resolve().parent / "splice-core" / "zig-out" / "bin" / "splice-core"
        core = str(guess) if guess.is_file() else ""
    if not core or not os.path.isfile(core):
        print("skip: no splice-core binary", file=sys.stderr)
        return 0
    test_unconfigured_image_errors(core)
    test_unsupported_video_errors(core)
    test_handoff_preserves_body_and_streams(core)
    test_truncated_upstream_sse_reports_error(core)
    print("strata vision handoff tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
