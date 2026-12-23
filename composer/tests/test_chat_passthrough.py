"""Generic chat passthrough: /v1/chat/completions forwards a served model to its
engine's native chat endpoint when no handoff block is configured."""
import json
import urllib.request
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hccomposer.router import RouteError, load_router, make_server
from test_router import serving

CHAT = {"model": "coder", "messages": [{"role": "user", "content": "implement the change"}], "max_tokens": 24}


@pytest.fixture
def stack() -> ExitStack:
    with ExitStack() as stack:
        yield stack


def chat_answer(text):
    return {"id": "chat-1", "object": "chat.completion", "created": 1, "model": "coder",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"total_tokens": 11}}


def configure(tmp_path, stack, extra=None, engine=None):
    calls = []

    class Engine(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(chat_answer("done")).encode())

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "coder"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    engine_url = stack.enter_context(serving(ThreadingHTTPServer(("127.0.0.1", 0), engine or Engine)))
    plan = {"model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
            "engines": {"apple": {"prefill_s": [0, 0.0032, 0], "decode_s": [0.044, 0]}},
            "links": {},
            "modes": [{"type": "single", "engine": "apple"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "ledger").mkdir()
    config = {"plan": "plan.json", "ledger": "ledger",
              "engines": {"apple": {"url": engine_url, "model": "coder", "aliases": ["alias-coder"]}}}
    config.update(extra or {})
    route = tmp_path / "route.json"
    route.write_text(json.dumps(config))
    return route, calls, engine_url


def test_chat_forwards_to_the_engine_that_serves_the_model(tmp_path, stack):
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    answer = router.complete_chat(CHAT)
    assert answer["choices"][0]["message"]["content"] == "done"
    assert calls == [{"model": "coder", **CHAT, "stream": False}]


def test_chat_resolves_aliases(tmp_path, stack):
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    answer = router.complete_chat({**CHAT, "model": "alias-coder"})
    assert answer["choices"][0]["message"]["content"] == "done"
    assert calls == [{"model": "coder", **CHAT, "stream": False}]


def test_chat_rejects_unknown_and_missing_models(tmp_path, stack):
    route, _, _ = configure(tmp_path, stack)
    router = load_router(route)
    with pytest.raises(RouteError) as err404:
        router.complete_chat({**CHAT, "model": "nobody"})
    assert err404.value.status == 404
    with pytest.raises(RouteError) as err400:
        router.complete_chat({**CHAT, "model": ""})
    assert err400.value.status == 400


def test_chat_keeps_the_handoff_model_exclusive_when_configured(tmp_path, stack):
    extra = {"handoff": {"planner": {"engine": "apple", "usd_per_million": 1},
                         "workers": {"quick": {"engine": "apple", "description": "routine", "usd_per_million": 0.5}},
                         "threshold": 0.9}}
    route, _, _ = configure(tmp_path, stack, extra=extra)
    router = load_router(route)
    with pytest.raises(RouteError) as err:
        router.complete_chat(CHAT)
    assert err.value.status == 404


def test_server_serves_chat_and_stream_frames(tmp_path, stack):
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    url = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))
    body = json.dumps(CHAT).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        reply = json.load(r)
    assert reply["choices"][0]["message"]["content"] == "done"
    assert calls[-1]["messages"][0]["content"] == "implement the change"
    assert calls[-1]["stream"] is False  # buffered upstream, re-framed locally

    stream = json.dumps({**CHAT, "stream": True}).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", stream,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        text = r.read().decode()
    assert "chat.completion.chunk" in text and "[DONE]" in text


def test_server_accepts_chunked_request_bodies(tmp_path, stack):
    """Modern fetch clients send chunked bodies; the handler must decode them."""
    import http.client

    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    url = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))
    port = int(url.rsplit(":", 1)[1])
    body = json.dumps(CHAT)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/v1/chat/completions")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders()
    conn.send(f"{len(body):x}\r\n".encode() + body.encode() + b"\r\n0\r\n\r\n")
    reply = conn.getresponse()
    parsed = json.loads(reply.read())
    assert reply.status == 200
    assert parsed["choices"][0]["message"]["content"] == "done"
    assert calls[-1]["messages"][0]["content"] == "implement the change"
    assert calls[-1]["stream"] is False  # buffered upstream, re-framed locally

def _failing_engine(payload=b"boom", status=200):
    """An engine that answers /health but fails the chat POST in one specific way."""
    class Engine(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if payload is not None:
                self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "coder"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    return Engine


@pytest.mark.parametrize("kwargs,why", [
    ({"status": 500}, "HTTP error"),
    ({"payload": b"<html>oops</html>"}, "unparseable JSON"),
    ({"payload": json.dumps({"error": {"message": "boom"}}).encode()}, "an error object"),
    ({"payload": None}, "a closed connection"),
])
def test_chat_maps_engine_failures_to_502(tmp_path, stack, kwargs, why):
    """A refused, 5xx, non-JSON or error-object engine reply is a 502, before any
    SSE headers go out; none of it is the caller's fault."""
    route, _, _ = configure(tmp_path, stack, engine=_failing_engine(**kwargs))
    router = load_router(route)
    with pytest.raises(RouteError) as err:
        router.complete_chat(CHAT)
    assert err.value.status == 502, why


def test_chat_stream_survives_a_reply_without_usage(tmp_path, stack):
    """A 200 without a usage block must still stream: the SSE frames carry
    usage: {} instead of dying after the headers are sent."""
    body = {k: v for k, v in chat_answer("done").items() if k != "usage"}
    route, _, _ = configure(tmp_path, stack, engine=_failing_engine(payload=json.dumps(body).encode()))
    router = load_router(route)
    url = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))
    req = urllib.request.Request(f"{url}/v1/chat/completions",
                                 json.dumps({**CHAT, "stream": True}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        frames = [json.loads(line[6:]) for line in r.read().decode().splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
    assert frames[0]["choices"][0]["delta"] == {"role": "assistant", "content": "done"}
    assert frames[-1]["usage"] == {}
