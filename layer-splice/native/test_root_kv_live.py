"""Parked roots on a real model at a chosen KV precision: exact against a cold worker, and released when dropped.

    python3 test_root_kv_live.py MODEL.gguf IDS.json ROOT_N --kv q8_0 [--ngl 99] [--n-ctx N] [--out result.json]

IDS.json is a list of token ids at least ROOT_N + 3 * SUFFIX long; use real text, or the greedy output is degenerate.
The cold worker has prefix reuse off and prefills the whole root for every suffix. The warm worker runs what the door
runs: seed, ROOT_SNAP, suffix, ROOT_RESTORE, next suffix, and ROOT_DROP. Run from native/ beside ls-worker-llamacpp.
"""

import argparse
import contextlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox

RESET, VERIFY, SNAP, RESTORE, DROP = 128, 8, 0x20000, 0x40000, 0x80000
SUFFIX, DECODE = 32, 48


class Worker:
    def __init__(self, a, name: str, env: dict[str, str]):
        self.session = f"rootkv-{name}-{os.getpid()}"
        self.report = Path(tempfile.mkdtemp(prefix="rootkv-")) / "report.json"
        self.w = mailbox.ChannelWriter.create(self.session, "rin", (1, a.root_n + 1024), "u32")
        mailbox.ChannelWriter.create(self.session, "rout", (1, 512), "u32")
        self.proc = subprocess.Popen(
            ["./ls-worker-llamacpp", "--model", a.model, "--session", self.session,
             "--layers", "0:99", "--first", "--last", "--chan-in", "rin", "--chan-out", "rout",
             "--n-ctx", str(a.n_ctx), "--threads", str(a.threads), "--n-gpu-layers", str(a.ngl),
             "--cache-type-k", a.kv, "--cache-type-v", a.kv, "--report", str(self.report)],
            env={**os.environ, **env})
        self.r = mailbox.ChannelReader.open(self.session, "rout", timeout_s=300)

    def send(self, ids: list[int], flags: int = 0) -> None:
        self.w.send_frame(struct.pack(f"<{len(ids)}I", *ids).ljust(self.w.info.capacity, b"\0"), (1, len(ids)), flags)

    def ask(self, ids: list[int], flags: int = 0) -> list[int]:
        self.send(ids, flags)
        frame, _, _, _ = self.r.recv_frame(deadline_ns=3600 * 10**9)
        return list(struct.unpack(f"<{len(frame) // 4}I", frame[: len(frame) // 4 * 4]))

    def private_mib(self) -> int:
        """Private memory only: mapped weights are file pages and do not count."""
        return int(re.search(r"RssAnon:\s+(\d+)", Path(f"/proc/{self.proc.pid}/status").read_text())[1]) >> 10

    def answer(self, suffix: list[int]) -> list[int]:
        """Every suffix row's argmax, then DECODE greedy tokens."""
        out = self.ask(suffix, VERIFY)[: len(suffix)]
        for _ in range(DECODE):
            out.append(self.ask([out[-1]])[0])
        return out

    def close(self) -> dict:
        with contextlib.suppress(Exception):
            self.w.finish()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        mailbox.destroy(self.session)
        return json.loads(self.report.read_text()) if self.report.exists() else {}


def timed(fn, *args):
    t = time.monotonic()
    got = fn(*args)
    return got, round((time.monotonic() - t) * 1e3, 1)


def run(a) -> dict:
    ids = json.loads(Path(a.ids).read_text())
    root = ids[: a.root_n]
    suffixes = [ids[a.root_n + i * SUFFIX : a.root_n + (i + 1) * SUFFIX] for i in range(3)]
    assert len(suffixes[-1]) == SUFFIX, "IDS.json is too short"
    res: dict = dict(model=Path(a.model).name, kv=a.kv, root_n=a.root_n, n_ctx=a.n_ctx, ngl=a.ngl)

    cold, refs, prefill = Worker(a, "cold", {"LS_LCP": "0"}), [], []
    for s in suffixes:
        cold.send([0], RESET)
        prefill.append(timed(cold.ask, root)[1])
        refs.append(cold.answer(s))
    cold.close()
    res |= dict(cold_prefill_ms=prefill, distinct_reference_ids=len({t for r in refs for t in r}))

    warm, mib = Worker(a, "warm", {}), {}
    warm.ask(root)
    mib["seeded"] = warm.private_mib()
    ack, res["snap_ms"] = timed(warm.ask, [0], SNAP)
    res["snap_status"] = ack[0]
    mib["parked"] = warm.private_mib()
    same, restore = [], []
    for i in (0, 1, 2, 0):
        got = warm.answer(suffixes[i])
        same.append(sum(x == y for x, y in zip(got, refs[i], strict=True)))
        ack, ms = timed(warm.ask, [0], RESTORE)
        restore.append((ack[0], ms))
    res |= dict(restore=restore, rows=len(refs[0]), identical=same)
    warm.ask([0], DROP)
    mib["dropped"] = warm.private_mib()
    res["restore_after_drop"] = warm.ask([0], RESTORE)[0]
    warm.ask([0], SNAP)
    mib["parked_again"] = warm.private_mib()
    warm.send([0], RESET)
    res["restore_after_reset"] = warm.ask([0], RESTORE)[0]
    mib["reset"] = warm.private_mib()
    res["private_mib"] = mib
    rep = warm.close()
    res |= dict(root_stats=rep.get("root_stats"), kv_cache=rep.get("kv_cache"))

    size = (res["root_stats"] or {}).get("bytes_peak", 0) >> 20
    res["root_mib"] = size
    slack = max(16, size // 10)
    res["checks"] = dict(
        snapped=res["snap_status"] == 0 and all(s == 0 for s, _ in restore),
        exact=all(n == res["rows"] for n in same),
        refused_when_gone=res["restore_after_drop"] != 0 and res["restore_after_reset"] != 0,
        drop_releases=mib["dropped"] <= mib["seeded"] + slack,
        reset_releases=mib["reset"] <= mib["seeded"] + slack,
    )
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("ids")
    p.add_argument("root_n", type=int)
    p.add_argument("--kv", default="q8_0")
    p.add_argument("--ngl", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--n-ctx", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args()
    a.n_ctx = a.n_ctx or a.root_n + 512
    result = run(a)
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    sys.exit(0 if all(result["checks"].values()) else 1)
