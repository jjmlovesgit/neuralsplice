"""Relay one engine's chat completion stream, one SSE event at a time and byte for byte.

The engine's own events carry what a re-framed reply loses: per-token deltas, tool-call indexes and heartbeats.
A caller takes the first event before it answers its client, so an engine that fails early is still an HTTP error.
After that the status line is gone, and a failure becomes an error event in place of [DONE].
"""
from __future__ import annotations

import json
from collections.abc import Generator
from http.client import HTTPException, HTTPResponse
from typing import Any

from .handoff import MAX_REPLY, stream_frames

BROKEN = (OSError, HTTPException, ValueError)  # what a dead, non-HTTP or nonsense engine raises


def _events(response: HTTPResponse) -> Generator[bytes]:
    """Whole events, each ending in its blank line. An event cut off by the end of the stream is dropped."""
    event = b""
    while line := response.readline(MAX_REPLY + 1):
        event += line
        if len(event) > MAX_REPLY:
            raise ValueError("oversized event")
        if not line.strip():
            if event.strip():
                yield event
            event = b""
    if _data(event) == b"[DONE]":  # some servers close right after it, without the blank line
        yield event.rstrip() + b"\n\n"


def _data(event: bytes) -> bytes:
    return next((line[5:].strip() for line in event.splitlines() if line.startswith(b"data:")), b"")


def checked_answer(answer: Any) -> dict[str, Any]:
    if (not isinstance(answer, dict) or answer.get("error") is not None
            or not isinstance(answer.get("choices"), list) or not answer["choices"]
            or not isinstance(answer["choices"][0], dict)
            or not isinstance(answer["choices"][0].get("message"), dict)):
        raise ValueError("malformed chat reply")
    return answer


def _buffered(response: HTTPResponse) -> Generator[bytes]:
    raw = response.read(MAX_REPLY + 1)
    if len(raw) > MAX_REPLY:
        raise ValueError("oversized reply")
    try:
        frames = [frame.encode() for frame in stream_frames(checked_answer(json.loads(raw)))]
    except LookupError as error:
        raise ValueError(f"malformed chat reply: no {error}") from error
    yield from frames


def relay(response: HTTPResponse, engine: str) -> Generator[bytes]:
    """Raises one of BROKEN only before the first event."""
    if response.headers.get_content_type() != "text/event-stream":
        yield from _buffered(response)  # the engine ignored "stream" and sent one JSON reply
        return
    events = _events(response)
    first = next(events, None)
    if first is None:
        raise ValueError("closed the stream without an event")
    if data := _data(first):
        frame = json.loads(data)
        if not isinstance(frame, dict) or frame.get("error") is not None:
            raise ValueError("opened the stream with an error")
    yield first
    problem = "ended the stream before [DONE]"
    try:
        for event in events:
            yield event
            if _data(event) == b"[DONE]":
                return
    except BROKEN as error:
        problem = f"broke off mid-stream: {error}"
    yield b"data: " + json.dumps({"error": {"code": 502, "message": f"{engine} {problem}"}}).encode() + b"\n\n"
