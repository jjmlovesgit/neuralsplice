"""Device decode of packed INT8 KV and IQ4_XS blocks against ggml's arithmetic, bit for bit."""

import numpy as np
import pytest
from conftest import require_mlx

from xkv import codecs, rope
from xkv.engines import mlx_cache
from xkv.tensor import Q8_0, EncodedTensor

mx = require_mlx()

FINITE = np.arange(65536, dtype=np.uint16)
FINITE = FINITE[np.isfinite(FINITE.view(np.float16))].view(np.float16)
DTYPES = [(mx.float32, np.float32), (mx.float16, np.float16)]


def _records():
    """Every finite fp16 scale against every int8 code, as [2, S, 4] received blocks."""
    rec = np.empty((2, len(FINITE), 4), codecs.Q8_0_BLOCK)
    rec["d"] = FINITE[:, None]
    rec["qs"] = np.arange(-128, 128, dtype=np.int8).reshape(2, 1, 4, 32)
    return rec


@pytest.mark.parametrize(("dtype", "np_dtype"), DTYPES, ids=["f32", "f16"])
def test_received_q8_0_blocks_decode_exactly_for_every_scale_and_code(dtype, np_dtype):
    rec = _records()
    t = EncodedTensor(Q8_0, (2, len(FINITE), 128), rope.HF, 0, {"d": rec["d"], "qs": rec["qs"]})
    assert codecs.q8_0_records(t.data["d"], t.data["qs"]) is rec
    with np.errstate(over="ignore"):
        want = codecs.q8_0_dequantize(rec["d"], rec["qs"]).astype(np_dtype)
    got = np.asarray(mlx_cache._float(t, mx, dtype))[0]
    assert got.dtype == want.dtype and got.tobytes() == want.tobytes()


def test_only_whole_untouched_blocks_count_as_records():
    rec = _records()[:, :64].copy()
    d, qs = rec["d"], rec["qs"]
    assert codecs.q8_0_records(d, qs) is rec
    for pair in ((d[:, :9], qs[:, :9]), (d[:, ::-1], qs[:, ::-1]), (d[::-1], qs[::-1]), (d, qs[..., ::-1]),
                 (d.copy(), qs.copy()), (d, rec.copy()["qs"])):
        assert codecs.q8_0_records(*pair) is None
        t = EncodedTensor(Q8_0, (*pair[0].shape[:2], 128), rope.HF, 0, {"d": pair[0], "qs": pair[1]})
        with np.errstate(over="ignore"):
            np.testing.assert_array_equal(np.asarray(mlx_cache._float(t, mx, mx.float32))[0], t.decode())


@pytest.mark.parametrize(("dtype", "np_dtype"), DTYPES, ids=["f32", "f16"])
def test_iq4_xs_matches_gguf_py(dtype, np_dtype):
    gguf = pytest.importorskip("gguf")
    from xkv.engines import mlx_iq4_xs

    blocks = np.random.default_rng(15).integers(0, 256, (len(FINITE), 136), dtype=np.uint8)
    blocks[:, :2] = FINITE.view(np.uint8).reshape(-1, 2)
    want = gguf.quants.dequantize(blocks, gguf.GGMLQuantizationType.IQ4_XS).reshape(-1)
    with np.errstate(over="ignore"):
        want = want.astype(np_dtype)
    got = np.asarray(mlx_iq4_xs.dequantize(blocks.tobytes(), dtype))
    np.testing.assert_array_equal(got, want)


def test_iq4_xs_rejects_a_partial_block():
    from xkv.engines import mlx_iq4_xs

    with pytest.raises(ValueError, match="multiple of 136"):
        mlx_iq4_xs.dequantize(bytes(137))
    assert mlx_iq4_xs.dequantize(b"").size == 0
