"""Decode GGUF IQ4_XS weight blocks on the MLX device.

block_iq4_xs { ggml_half d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128]; } holds 256 values in 136
bytes. Each run of 32 has a 6-bit level, and y = d * (level - 32) * grid[nibble], as in ggml's
dequantize_row_iq4_xs. The product needs at most 23 significant bits, so float32 is exact on every
backend and a narrower dtype rounds once.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx
import numpy as np

BLOCK_BYTES = 136
BLOCK_VALUES = 256
GRID = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

# One thread per run of 32 values.
_SOURCE = """
const uint run = thread_position_in_grid.x, index = thread_position_in_grid.y;
const device uchar* block = blocks + index * 136;
const uint high = *(const device ushort*)(block + 2);
const int level = ((block[4 + run / 2] >> (4 * (run % 2))) & 15) | (((high >> (2 * run)) & 3) << 4);
const float scale = float(*(const device half*)block) * (level - 32);
const device uchar* q = block + 8 + run * 16;
device T* y = out + index * 256 + run * 32;
for (uint i = 0; i < 16; ++i) {
    y[i] = T(scale * iq4_grid[q[i] & 15]);
    y[i + 16] = T(scale * iq4_grid[q[i] >> 4]);
}
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="xkv_iq4_xs", input_names=["blocks"], output_names=["out"], source=_SOURCE,
        header=f"constant float iq4_grid[16] = {{{', '.join(f'{g}.f' for g in GRID)}}};",
        compile_options={"math_mode": "safe"},
    )


def dequantize(blocks, dtype=mx.float16) -> mx.array:
    """The values of whole IQ4_XS blocks (bytes or a uint8 array) as one flat array of dtype."""
    raw = mx.array(np.frombuffer(blocks, np.uint8))
    if raw.size % BLOCK_BYTES:
        raise ValueError(f"IQ4_XS data of {raw.size} bytes is not a multiple of {BLOCK_BYTES}")
    n = raw.size // BLOCK_BYTES
    if n and mx.metal.is_available() and mx.default_device() == mx.gpu:
        return _kernel()(
            inputs=[raw], template=[("T", dtype)], grid=(8, n, 1), threadgroup=(8, min(32, n), 1),
            output_shapes=[(n * BLOCK_VALUES,)], output_dtypes=[dtype],
        )[0]
    raw = raw.reshape(n, BLOCK_BYTES)
    low, high = raw[:, 4:8], raw[:, 2:4].view(mx.uint16).astype(mx.int32)
    level = mx.stack([low & 15, low >> 4], axis=-1).reshape(n, 8).astype(mx.int32)
    level = level | (((high >> (2 * mx.arange(8))) & 3) << 4)
    scale = raw[:, :2].view(mx.float16).astype(mx.float32) * (level - 32)
    q = raw[:, 8:].reshape(n, 8, 16)
    values = mx.array(GRID, mx.float32)[mx.concatenate([q & 15, q >> 4], axis=-1)]
    return (values * scale[..., None]).reshape(-1).astype(dtype)
