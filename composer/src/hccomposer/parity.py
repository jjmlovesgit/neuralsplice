from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from hccomposer import __version__

Token = int | str
Basis = Literal["tokens", "text"]
_UNIT = {"tokens": "token", "text": "character"}


def _long_context_prompt() -> str:
    records = "\n".join(
        f"Record {i}: sensor S{i % 17} read {(i * 7919) % 1000} units at hour {i % 24} in zone {chr(65 + i % 6)}."
        for i in range(400)
    )
    return f"{records}\n\nWhich sensor produced Record 287, and what did it read? Answer in one sentence."


DEFAULT_PROMPTS: tuple[str, ...] = (
    "List the first eight prime numbers, separated by commas.",
    'def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number iteratively."""\n',
    "A train leaves at 14:05 and arrives at 17:52. How many minutes is the trip? Show the arithmetic.",
    "Traduis en français puis en japonais : « The cache is warm and the queue is empty. »",
    _long_context_prompt(),
)


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: tuple[Token, ...] | None
    logprobs: tuple[float, ...] | None
    # Per-position runner-up candidates [(id, logprob), (id, logprob)] — the evidence a
    # cross-backend argmax tie needs. None when the engine cannot report alternatives.
    top2: tuple[tuple[tuple[Token, float], ...], ...] | None = None


class Runner(Protocol):
    def generate(self, prompt: str, max_new_tokens: int) -> Generation: ...


@dataclass(frozen=True)
class PromptResult:
    prompt_sha256: str
    basis: Basis
    compared: int
    first_divergence: int | None
    max_logprob_delta: float | None
    reference_stable: bool
    candidate_stable: bool
    # Position calibrated as a backend argmax tie (mutual top-2, both margins under the
    # gate limit) — first_divergence still records where the streams split.
    tied_at: int | None = None
    tie_margin_seen: float | None = None


@dataclass(frozen=True)
class ParityReceipt:
    mode: str
    fingerprint: str
    passed: bool
    reasons: tuple[str, ...]
    prompts: tuple[PromptResult, ...]
    max_new_tokens: int
    repeats: int
    max_logprob_delta_limit: float | None
    created_at: str
    tool_version: str
    tie_margin_limit: float | None = None


def _units(generation: Generation, basis: Basis) -> Sequence[Token]:
    return generation.tokens if basis == "tokens" and generation.tokens is not None else generation.text


def _first_divergence(a: Sequence[Token], b: Sequence[Token]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _max_logprob_delta(ref: Generation, cand: Generation, upto: int) -> float | None:
    if ref.logprobs is None or cand.logprobs is None:
        return None
    return max((abs(r - c) for r, c in zip(ref.logprobs[:upto], cand.logprobs[:upto], strict=False)), default=0.0)


def _tie_margins(ref: Generation, cand: Generation, pos: int, limit: float) -> float | None:
    """A flip is backend noise only when both engines put the same two tokens on top and
    neither was confident — the near-tie policy the e2e verifier documents (both margins
    under the limit). Confident disagreement on either side is a real miss."""
    if ref.top2 is None or cand.top2 is None or pos >= len(ref.top2) or pos >= len(cand.top2):
        return None
    rt, ct = ref.top2[pos], cand.top2[pos]
    if len(rt) < 2 or len(ct) < 2 or {t for t, _ in rt} != {t for t, _ in ct}:
        return None
    # Engines do not promise top_logprobs arrive sorted — an ascending pair
    # yields a negative margin that always ties. Sort before the diff.
    r0, r1 = sorted((p for _, p in rt), reverse=True)[:2]
    c0, c1 = sorted((p for _, p in ct), reverse=True)[:2]
    margin = max(r0 - r1, c0 - c1)
    return margin if margin < limit else None


def compare_prompt(
    prompt: str,
    references: Sequence[Generation],
    candidates: Sequence[Generation],
    *,
    tie_margin: float = 0.0,
) -> PromptResult:
    basis: Basis = "tokens" if all(g.tokens is not None for g in (*references, *candidates)) else "text"
    ref_units = _units(references[0], basis)
    divergences = [d for c in candidates if (d := _first_divergence(ref_units, _units(c, basis))) is not None]
    first = min(divergences, default=None)
    compared = len(ref_units) if first is None else first
    deltas = [d for c in candidates if (d := _max_logprob_delta(references[0], c, compared)) is not None]
    tied, tie_seen = None, None
    if first is not None and tie_margin > 0:
        margins = [m for c in candidates
                   if first < len(_units(c, basis)) and _units(c, basis)[first] != ref_units[first]
                   and (m := _tie_margins(references[0], c, first, tie_margin)) is not None]
        if len(margins) == len(divergences):
            tied, tie_seen = first, max(margins)
    return PromptResult(
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        basis=basis,
        compared=compared,
        first_divergence=first,
        tied_at=tied,
        tie_margin_seen=tie_seen,
        max_logprob_delta=max(deltas) if basis == "tokens" and len(deltas) == len(candidates) else None,
        reference_stable=all(_units(g, basis) == ref_units for g in references[1:]),
        candidate_stable=all(_units(g, basis) == _units(candidates[0], basis) for g in candidates[1:]),
    )


def _failures(index: int, result: PromptResult, limit: float | None) -> list[str]:
    reasons = []
    if not result.reference_stable:
        reasons.append(f"prompt {index}: reference output changes between runs")
    if not result.candidate_stable:
        reasons.append(f"prompt {index}: candidate output changes between runs")
    if result.first_divergence is not None and result.tied_at != result.first_divergence:
        reasons.append(f"prompt {index}: candidate diverges at {_UNIT[result.basis]} {result.first_divergence}")
    elif result.compared == 0:
        reasons.append(f"prompt {index}: neither engine produced output, so nothing was compared")
    if limit is not None:
        if result.max_logprob_delta is None:
            reasons.append(f"prompt {index}: logprobs unavailable for the required delta check")
        elif result.max_logprob_delta > limit:
            reasons.append(f"prompt {index}: logprob delta {result.max_logprob_delta:.3g} exceeds {limit:.3g}")
    return reasons


def run_parity_gate(
    reference: Runner,
    candidate: Runner,
    *,
    mode: str,
    fingerprint: str,
    created_at: str,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    max_new_tokens: int = 64,
    repeats: int = 2,
    max_logprob_delta: float | None = None,
    tie_margin: float = 0.1,
) -> ParityReceipt:
    if repeats < 2:
        raise ValueError("determinism needs at least two runs per engine")
    if not prompts:
        raise ValueError("the gate needs at least one prompt")
    results = tuple(
        compare_prompt(
            prompt,
            [reference.generate(prompt, max_new_tokens) for _ in range(repeats)],
            [candidate.generate(prompt, max_new_tokens) for _ in range(repeats)],
            tie_margin=tie_margin,
        )
        for prompt in prompts
    )
    reasons = tuple(r for i, result in enumerate(results) for r in _failures(i, result, max_logprob_delta))
    return ParityReceipt(
        mode=mode,
        fingerprint=fingerprint,
        passed=not reasons,
        reasons=reasons,
        prompts=results,
        max_new_tokens=max_new_tokens,
        repeats=repeats,
        max_logprob_delta_limit=max_logprob_delta,
        tie_margin_limit=tie_margin,
        created_at=created_at,
        tool_version=__version__,
    )


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def fingerprint(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config)).hexdigest()


class ParityLedger:
    """Content-addressed receipts: a file's name is the sha256 of its bytes, so edits are detectable.
    A fingerprint is active while its most recent receipt passed."""

    # Retention policy: receipts older than MAX_AGE_S are deleted, then the
    # oldest surviving receipts are deleted until the ledger fits MAX_BYTES.
    # Applied on every record() so the cap exists before the first receipt lands.
    MAX_BYTES = 256 << 20  # 256 MiB
    MAX_AGE_S = 30 * 24 * 3600  # 30 days

    def __init__(self, directory: Path):
        self.directory = directory

    def _prune(self, now: float) -> None:
        entries = sorted(
            ((path.stat().st_mtime, path.stat().st_size, path) for path in self.directory.glob("*.json")),
            key=lambda entry: entry[0],
        )
        for mtime, _size, path in entries:
            if now - mtime > self.MAX_AGE_S:
                path.unlink(missing_ok=True)
        remaining = [entry for entry in entries if now - entry[0] <= self.MAX_AGE_S]
        total = sum(entry[1] for entry in remaining)
        while remaining and total > self.MAX_BYTES:
            total -= remaining[0][1]
            remaining[0][2].unlink(missing_ok=True)
            remaining.pop(0)

    def record(self, receipt: ParityReceipt) -> Path:
        data = canonical_json(asdict(receipt))
        path = self.directory / f"{hashlib.sha256(data).hexdigest()}.json"
        self.directory.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temp = path.with_suffix(".tmp")
            temp.write_bytes(data)
            temp.replace(path)
        self._prune(time.time())
        return path

    def load(self) -> tuple[list[dict[str, Any]], list[Path]]:
        receipts, tampered = [], []
        for path in sorted(self.directory.glob("*.json")):
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == path.stem:
                receipts.append(json.loads(data))
            else:
                tampered.append(path)
        return receipts, tampered

    def active_fingerprints(self) -> set[str]:
        receipts, _ = self.load()
        latest = {r["fingerprint"]: r for r in sorted(receipts, key=lambda r: r["created_at"])}
        return {fp for fp, receipt in latest.items() if receipt["passed"]}
