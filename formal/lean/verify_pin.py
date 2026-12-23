#!/usr/bin/env python3
"""Stop on source drift. Review the model before updating any digest."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "xkv-bridge/xkv/wire.py": "fa34ad01dbc93423abd196459f5436555517f6308092bddf19374003035ec2ff",
    "layer-splice/layersplice/spec_verify_batch.py": "77269b06a0eb7c80a4e5ea39a41f5e419de454b740d17b76788976fe0b0db7ff",
    "layer-splice/native/splice-core/src/driver.zig": "50b47a0ae07e3161ab51fe65ec4d4ce25010e8a0d29c814dceae72963f544703",
    "layer-splice/native/ls_q4_rejection.h": "1526bc5ff1accede9b7be9154f4cd58c80172f6245aa97564779d2e19a4f00c0",
    "layer-splice/native/ls_q4_sample_window.h": "10df7e7fe1db08985574ae1c05dd4dacaf1e6f8d122d803bf902edb8e14d14c2",
    "layer-splice/layersplice/ls_bench.py": "9253dea0f2e8ac726cda138402f74b3abec49a40432c5efa4b31ac08eed12d1b",
    "layer-splice/native/ls_worker_llamacpp.cpp": "44acc1d5c97ac717f5189a9c75cfc964a3a8f1585d8ed50eaedda6556496cfc9",
    "layer-splice/native/econ_gate.h": "110368b4f8a1e77c75cfc7203e6e301395e52e8175727bf586d4d836a1b9d4a2",
    "layer-splice/native/cuda_verify.h": "65eedea495154a07c1f62859b17287eb62b3588c00b8a12ee10030fb196fabcc",
    "layer-splice/native/verify_rows.h": "62f24f588dc1cd736567bdad630d2fd62ab5af133dc562d86246d26a394b6200",
    "layer-splice/native/llama-cuda-verify.patch": "ab28e3b06a02ea80cc09b21504fc66d0f28661208631dbccdf41d7429e63e3c1",
}

if __name__ == "__main__":
    stale = [name for name, digest in PINS.items()
             if sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if stale:
        raise SystemExit("Lean model needs review: " + ", ".join(stale))
    print(f"{len(PINS)} source pins match")
