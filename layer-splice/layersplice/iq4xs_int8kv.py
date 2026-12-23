"""Cross-engine IQ4_XS weight and INT8 KV codecs.

The numerical paths are transcribed from the engine sources, not from each other:

* llama.cpp ``fb8774a79f7138415cb6d48d5fc85c632bfcdc0f``
  ``ggml/src/ggml-quants.c`` ``quantize_row_q8_0_ref``, ``dequantize_row_q8_0``,
  ``dequantize_row_iq4_xs`` and ``ggml/src/ggml-common.h`` ``block_q8_0``,
  ``block_iq4_xs``, ``kvalues_iq4nl``. ``roundf`` is half away from zero.
  Codes come from the float32 scale; only the stored scale is rounded to fp16.
* Strata Q4Lite ``engine/src/q4lite/q4_attn.cu`` ``k_halo_kv_append_i8_slots``
  and ``attn_kv_pool_specs``. INT8 groups are 64 values, the scale is
  ``fp16(amax / 127)``, and ``__float2int_rn`` clamps to [-127, 127].
  IQ4_XS superblocks are the shared GGUF weight layout both workers must
  reconstruct. Strata's consumer expands scales before the nibble walk so a
  transcription error cannot hide behind the llama.cpp loop.

Decoding is exact in float32: a Q8_0 product needs at most 18 significant bits
and an IQ4_XS product 23. All INT8 KV error is made when quantizing, and
``llama_q8_0_error_bound`` and ``strata_int8_error_bound`` bound it.

Wire sizes are little-endian, matching the Linux x86_64 workers.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
QK_K = 256
QK8_0 = 32
STRATA_GROUP = 64
IQ4_XS_BLOCK_BYTES = 2 + 2 + QK_K // 64 + QK_K // 2  # 136
Q8_0_BLOCK_BYTES = 2 + QK8_0  # 34


def f32_to_f16_bits(value: float) -> int:
    """IEEE binary16, ties to even. Overflow saturates to infinity, as device fp16 does."""
    number = float(value)
    try:
        packed = struct.pack("<e", number)
    except OverflowError:
        sign = 0x8000 if math.copysign(1.0, number) < 0 else 0
        return sign | 0x7C00
    return struct.unpack("<H", packed)[0]


def f16_bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def _f32(value: float) -> float:
    """Round to float32. Python's float64 +, * and / then round to exactly what C float gives."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _finite(values: list[float], group: int, what: str) -> None:
    if len(values) % group:
        raise ValueError(f"{what} length {len(values)} is not a multiple of {group}")
    if any(not math.isfinite(item) for item in values):
        raise ValueError(f"{what} values must be finite")


def round_half_away(value: float) -> int:
    """C ``roundf`` for finite values: halfway cases go away from zero."""
    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def round_nearest_even(value: float) -> int:
    """CUDA ``__float2int_rn`` for finite values in the int32 range."""
    if value >= 0:
        floor = math.floor(value)
        fraction = value - floor
        if fraction > 0.5 or (fraction == 0.5 and floor % 2):
            return floor + 1
        return floor
    ceil = math.ceil(value)
    fraction = ceil - value
    if fraction > 0.5 or (fraction == 0.5 and ceil % 2):
        return ceil - 1
    return ceil


def llama_q8_0_quantize(values: list[float]) -> bytes:
    """``quantize_row_q8_0_ref``: groups of 32, float32 inverse scale, fp16 stored scale."""
    _finite(values, QK8_0, "llama.cpp q8_0")
    out = bytearray()
    for start in range(0, len(values), QK8_0):
        group = [_f32(item) for item in values[start : start + QK8_0]]
        scale = _f32(max(abs(item) for item in group) / 127.0)
        inverse = _f32(1.0 / scale) if scale else 0.0
        codes = (round_half_away(_f32(item * inverse)) for item in group)
        out += struct.pack("<H32b", f32_to_f16_bits(scale), *codes)
    return bytes(out)


def llama_q8_0_error_bound(amax: float) -> float:
    """Largest ``|x - decoded|`` in a Q8_0 block whose largest magnitude is ``amax``.

    Half a step of the float32 scale, plus 127 times what fp16 storage moves that scale.
    The two float32 roundings before ``roundf`` shift a code by less than 255 * 2**-24.
    About 0.0044 * amax while the scale is a normal fp16 (amax >= 127 * 2**-14).
    """
    scale = _f32(amax / 127.0)
    stored = f16_bits_to_f32(f32_to_f16_bits(scale))
    return scale * (0.5 + 255 * 2**-24) + 127 * abs(scale - stored)


def strata_int8_error_bound(amax: float) -> float:
    """The same bound for a Strata group of 64. Codes come from the stored scale, so its
    rounding costs nothing until a code clamps at 127."""
    stored = f16_bits_to_f32(f32_to_f16_bits(amax / 127.0))
    return max(stored * (0.5 + 128 * 2**-24), amax - 127 * stored)


def llama_q8_0_dequantize(blob: bytes) -> list[float]:
    if len(blob) % Q8_0_BLOCK_BYTES:
        raise ValueError(f"q8_0 blob length {len(blob)} is not a multiple of {Q8_0_BLOCK_BYTES}")
    out: list[float] = []
    for start in range(0, len(blob), Q8_0_BLOCK_BYTES):
        block = blob[start : start + Q8_0_BLOCK_BYTES]
        scale = f16_bits_to_f32(struct.unpack_from("<H", block)[0])
        codes = struct.unpack_from("<32b", block, 2)
        out.extend(code * scale for code in codes)
    return out


def strata_int8_quantize(values: list[float]) -> tuple[list[int], list[int]]:
    """Strata non-FP8 int8 append: groups of 64, round-to-nearest-even, clamp."""
    _finite(values, STRATA_GROUP, "strata-q4 int8")
    codes: list[int] = []
    scales: list[int] = []
    for start in range(0, len(values), STRATA_GROUP):
        group = values[start : start + STRATA_GROUP]
        amax = max(abs(item) for item in group)
        bits = f32_to_f16_bits(amax / 127.0)
        scale = f16_bits_to_f32(bits)
        scales.append(bits)
        for item in group:
            code = 0
            if scale > 0.0:
                code = round_nearest_even(item / scale)
                code = -127 if code < -127 else 127 if code > 127 else code
            codes.append(code)
    return codes, scales


def strata_int8_dequantize(codes: list[int], scales: list[int]) -> list[float]:
    if len(codes) != len(scales) * STRATA_GROUP:
        raise ValueError("strata int8 codes do not match one scale per 64 values")
    out: list[float] = []
    for index, code in enumerate(codes):
        out.append(code * f16_bits_to_f32(scales[index // STRATA_GROUP]))
    return out


def llama_kv_plane_bytes(n_layers: int, n_kv_heads: int, head_dim: int, n_ctx: int, kind: str) -> int:
    """Bytes for one K or V plane. Quantized head dims that are not block-aligned are refused."""
    if min(n_layers, n_kv_heads, head_dim, n_ctx) <= 0:
        return 0
    if kind == "f16":
        elem = 2
    elif kind == "q8_0":
        if head_dim % QK8_0:
            return 0
        elem = Q8_0_BLOCK_BYTES / QK8_0
    else:
        return 0
    return int(n_layers * n_kv_heads * head_dim * n_ctx * elem)


def strata_kv_per_cell_bytes(n_kv_heads: int, head_dim: int, fmt: str) -> int:
    """One attention layer, one token, K and V together. Matches ``attn_kv_pool_specs``."""
    if n_kv_heads <= 0 or head_dim <= 0:
        return 0
    if fmt == "fp16":
        return 2 * n_kv_heads * head_dim * 2
    if fmt == "int8":
        if head_dim % STRATA_GROUP:
            return 0
        scale = n_kv_heads * (head_dim // STRATA_GROUP) * 2
        return 2 * n_kv_heads * head_dim + 2 * scale
    return 0


def strata_kv_pool_bytes(n_layers: int, n_kv_heads: int, head_dim: int, n_tokens: int, fmt: str) -> int:
    """Token count is rounded up to Strata's 4-token pages."""
    per_cell = strata_kv_per_cell_bytes(n_kv_heads, head_dim, fmt)
    if n_layers <= 0 or n_tokens <= 0 or per_cell == 0:
        return 0
    pages = (n_tokens + 3) // 4
    return n_layers * pages * 4 * per_cell


def pack_iq4_xs_block(scale: float, scales_h: int, scales_l: bytes, qs: bytes) -> bytes:
    if len(scales_l) != QK_K // 64 or len(qs) != QK_K // 2 or not 0 <= scales_h <= 0xFFFF:
        raise ValueError("IQ4_XS block fields have the wrong width")
    try:
        scale_bits = struct.pack("<e", float(scale))
    except OverflowError as exc:
        raise ValueError("IQ4_XS superblock scale does not fit fp16") from exc
    return scale_bits + struct.pack("<H", scales_h) + bytes(scales_l) + bytes(qs)


def _iq4_scales(scales_h: int, scales_l: bytes) -> list[int]:
    return [
        ((scales_l[block // 2] >> (4 * (block % 2))) & 0xF) | (((scales_h >> (2 * block)) & 3) << 4)
        for block in range(QK_K // 32)
    ]


def llama_iq4_xs_dequantize(blob: bytes) -> list[float]:
    """``dequantize_row_iq4_xs``: eight 32-wide blocks, ``dl = d * (ls - 32)``."""
    if len(blob) % IQ4_XS_BLOCK_BYTES:
        raise ValueError(f"IQ4_XS blob length {len(blob)} is not a multiple of {IQ4_XS_BLOCK_BYTES}")
    out: list[float] = []
    for start in range(0, len(blob), IQ4_XS_BLOCK_BYTES):
        block = blob[start : start + IQ4_XS_BLOCK_BYTES]
        scale = f16_bits_to_f32(struct.unpack_from("<H", block)[0])
        scales_h = struct.unpack_from("<H", block, 2)[0]
        scales_l = block[4:8]
        qs = block[8:]
        for block_index in range(QK_K // 32):
            level = ((scales_l[block_index // 2] >> (4 * (block_index % 2))) & 0xF) | (
                ((scales_h >> (2 * block_index)) & 3) << 4
            )
            local = scale * (level - 32)
            nibbles = qs[block_index * 16 : block_index * 16 + 16]
            out.extend(local * KVALUES_IQ4NL[byte & 0xF] for byte in nibbles)
            out.extend(local * KVALUES_IQ4NL[byte >> 4] for byte in nibbles)
    return out


def strata_iq4_xs_dequantize(blob: bytes) -> list[float]:
    """Same GGUF superblock, parsed as a scale table before the nibble walk."""
    if len(blob) % IQ4_XS_BLOCK_BYTES:
        raise ValueError(f"IQ4_XS blob length {len(blob)} is not a multiple of {IQ4_XS_BLOCK_BYTES}")
    out: list[float] = []
    for start in range(0, len(blob), IQ4_XS_BLOCK_BYTES):
        block = blob[start : start + IQ4_XS_BLOCK_BYTES]
        scale = f16_bits_to_f32(struct.unpack_from("<H", block)[0])
        levels = _iq4_scales(struct.unpack_from("<H", block, 2)[0], block[4:8])
        qs = block[8:]
        low = [byte & 0xF for byte in qs]
        high = [byte >> 4 for byte in qs]
        for block_index, level in enumerate(levels):
            local = scale * (level - 32)
            base = block_index * 16
            out.extend(local * KVALUES_IQ4NL[low[base + item]] for item in range(16))
            out.extend(local * KVALUES_IQ4NL[high[base + item]] for item in range(16))
    return out


def lcg_row(seed: int, length: int) -> list[float]:
    """Deterministic fixture in [-2, 2). Numerical Recipes LCG, not ``random``."""
    state = seed & 0xFFFFFFFF
    row: list[float] = []
    for _ in range(length):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        row.append(state / 2**32 * 4.0 - 2.0)
    return row


@dataclass(frozen=True)
class KvParityCell:
    engine: str
    plane: str
    fixture: str
    n_kv_heads: int
    head_dim: int
    n_tokens: int
    nbytes: int
    max_abs_err: float
    max_cross_err: float
    err_bound: float


def _plane(values: list[float], engine: str) -> tuple[list[float], int, float]:
    """Decoded values, stored bytes, and the largest error bound of any group."""
    if engine == "llamacpp":
        blob = llama_q8_0_quantize(values)
        decoded, nbytes, group, bound = llama_q8_0_dequantize(blob), len(blob), QK8_0, llama_q8_0_error_bound
    elif engine == "strata-q4":
        codes, scales = strata_int8_quantize(values)
        nbytes = len(codes) + 2 * len(scales)
        decoded, group, bound = strata_int8_dequantize(codes, scales), STRATA_GROUP, strata_int8_error_bound
    else:
        raise ValueError(engine)
    peaks = (max(map(abs, values[start : start + group])) for start in range(0, len(values), group))
    return decoded, nbytes, max(map(bound, peaks))


def kv_parity_matrix(
    fixtures: dict[str, list[float]],
    *,
    n_kv_heads: int,
    head_dim: int,
    n_tokens: int,
) -> list[KvParityCell]:
    """Quantize each named row with both engines and record reconstruction error."""
    cells: list[KvParityCell] = []
    for name, row in fixtures.items():
        if len(row) != n_kv_heads * head_dim * n_tokens:
            raise ValueError(f"{name} has {len(row)} values, expected one packed KV row")
        restored = {engine: _plane(row, engine) for engine in ("llamacpp", "strata-q4")}
        cross = max(
            abs(left - right)
            for left, right in zip(restored["llamacpp"][0], restored["strata-q4"][0], strict=True)
        )
        for engine, (decoded, nbytes, bound) in restored.items():
            error = max(abs(original - got) for original, got in zip(row, decoded, strict=True))
            cells.append(
                KvParityCell(
                    engine, "KV", name, n_kv_heads, head_dim, n_tokens, nbytes, error, cross, bound
                )
            )
    return cells
