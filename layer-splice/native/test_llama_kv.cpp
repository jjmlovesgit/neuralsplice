#include "ls_llama_kv.h"

#include <cassert>
#include <cstdio>
#include <sstream>

static void test_kv_type_parsing_and_names() {
    LsLlamaKvType t = LsLlamaKvType::F16;
    assert(ls_llama_parse_kv_type("f16", t) && t == LsLlamaKvType::F16);
    assert(ls_llama_parse_kv_type("FP16", t) && t == LsLlamaKvType::F16);
    assert(ls_llama_parse_kv_type("q8_0", t) && t == LsLlamaKvType::Q8_0);
    assert(ls_llama_parse_kv_type("Q8_0", t) && t == LsLlamaKvType::Q8_0);
    assert(ls_llama_parse_kv_type("int8", t) && t == LsLlamaKvType::Q8_0);
    assert(ls_llama_parse_kv_type("q8", t) && t == LsLlamaKvType::Q8_0);
    assert(ls_llama_parse_kv_type("bf16", t) && t == LsLlamaKvType::BF16);
    assert(ls_llama_parse_kv_type("f32", t) && t == LsLlamaKvType::F32);
    assert(ls_llama_parse_kv_type("q4_0", t) && t == LsLlamaKvType::Q4_0);
    assert(ls_llama_parse_kv_type("q4_1", t) && t == LsLlamaKvType::Q4_1);
    assert(ls_llama_parse_kv_type("q5_0", t) && t == LsLlamaKvType::Q5_0);
    assert(ls_llama_parse_kv_type("q5_1", t) && t == LsLlamaKvType::Q5_1);
    assert(!ls_llama_parse_kv_type("", t));
    assert(!ls_llama_parse_kv_type(nullptr, t));
    assert(!ls_llama_parse_kv_type("seal4", t));
    assert(!ls_llama_parse_kv_type("fp8", t));

    assert(std::string(ls_llama_kv_type_name(LsLlamaKvType::F16)) == "f16");
    assert(std::string(ls_llama_kv_type_name(LsLlamaKvType::Q8_0)) == "q8_0");
    assert(!ls_llama_kv_is_quantized(LsLlamaKvType::F16));
    assert(!ls_llama_kv_is_quantized(LsLlamaKvType::BF16));
    assert(ls_llama_kv_is_quantized(LsLlamaKvType::Q8_0));
    assert(ls_llama_kv_is_quantized(LsLlamaKvType::Q4_0));
}

static void test_kv_byte_reduction_240k() {
    // Qwen4-35B-A3B style hybrid: 10 attention layers, 2 KV heads, head_dim 256 at 240K (245760).
    const int n_ctx = 245760;
    const uint64_t f16 = ls_llama_kv_total_bytes(10, 2, 256, 256, n_ctx, LsLlamaKvType::F16, LsLlamaKvType::F16);
    const uint64_t q8  = ls_llama_kv_total_bytes(10, 2, 256, 256, n_ctx, LsLlamaKvType::Q8_0, LsLlamaKvType::Q8_0);
    assert(f16 == 5033164800ull);
    // q8_0 is 34 bytes per 32 elements = 17/32 of f16 (1.882x reduction).
    assert(q8 * 32 == f16 * 17);
    assert(q8 < f16 / 2 + (f16 / 16));
    // Unaligned head_dim for quantized KV must be rejected cleanly.
    assert(ls_llama_kv_plane_bytes(10, 2, 30, n_ctx, LsLlamaKvType::Q8_0) == 0);
}

static void test_iq4_xs_detection() {
    assert(ls_llama_is_iq4_xs_ftype(30));
    assert(!ls_llama_is_iq4_xs_ftype(15)); // Q4_K_M
    assert(!ls_llama_is_iq4_xs_ftype(25)); // IQ4_NL
    assert(ls_llama_is_iq4_xs_name("Qwen4-35B-A3B-IQ4_XS.gguf"));
    assert(ls_llama_is_iq4_xs_name("/models/qwen4-iq4-xs.gguf"));
    assert(!ls_llama_is_iq4_xs_name("Qwen4-35B-A3B-Q4_K_M.gguf"));
    assert(!ls_llama_is_iq4_xs_name(nullptr));
}

static void test_exactness_and_flash_attn_gates() {
    // Quantized V requires Flash Attention; F16 V does not.
    assert(!ls_llama_kv_needs_flash_attn(LsLlamaKvType::F16, LsLlamaKvType::F16));
    assert(!ls_llama_kv_needs_flash_attn(LsLlamaKvType::Q8_0, LsLlamaKvType::F16));
    assert(ls_llama_kv_needs_flash_attn(LsLlamaKvType::Q8_0, LsLlamaKvType::Q8_0));
    assert(ls_llama_kv_needs_flash_attn(LsLlamaKvType::F16, LsLlamaKvType::Q4_0));

    // Quantized KV is allowed for whole-model workers (no KV wire transfer),
    // and refused when chan_kv / chan_kv_in transfers bf16 KV planes.
    assert(ls_llama_kv_wire_compatible(LsLlamaKvType::Q8_0, LsLlamaKvType::Q8_0, false, false));
    assert(!ls_llama_kv_wire_compatible(LsLlamaKvType::Q8_0, LsLlamaKvType::Q8_0, true, false));
    assert(!ls_llama_kv_wire_compatible(LsLlamaKvType::Q8_0, LsLlamaKvType::F16, false, true));
    assert(ls_llama_kv_wire_compatible(LsLlamaKvType::F16, LsLlamaKvType::F16, true, true));
}

static void test_parked_root_240k_budget_and_accounting() {
    // 48 GiB host with 32 GiB available -> min(32/2, 32-10, 8 GiB cap) = 8 GiB,
    // which fits a ~4.3 GiB 240K q8_0 parked-root snapshot cleanly (legacy cap was 1 GiB).
    {
        std::istringstream mem("MemTotal:       50331648 kB\nMemAvailable:   33554432 kB\n");
        const size_t limit = ls_llama_host_root_limit(mem, size_t(4) << 30);
        assert(limit == (size_t(8) << 30));
        const size_t root_240k = size_t(4500) << 20; // ~4.4 GiB
        assert(ls_llama_root_can_admit(root_240k, limit));
        assert(ls_llama_snap_growth_cap(root_240k, limit) == root_240k);
        assert(!ls_llama_root_can_admit(size_t(9) << 30, limit));
        assert(ls_llama_snap_growth_cap(size_t(9) << 30, limit) == 0);
    }
    // Tight host: 16 GiB total, 5 GiB available -> floor is 4 GiB, leaving 1 GiB headroom.
    {
        std::istringstream mem("MemTotal:       16777216 kB\nMemAvailable:    5242880 kB\n");
        const size_t limit = ls_llama_host_root_limit(mem, size_t(4) << 30);
        assert(limit == (size_t(1) << 30));
        assert(!ls_llama_root_can_admit(size_t(2) << 30, limit));
    }
    // Zero MemAvailable must refuse all parked roots.
    {
        std::istringstream mem("MemTotal:       16777216 kB\nMemAvailable:          0 kB\n");
        assert(ls_llama_host_root_limit(mem, size_t(4) << 30) == 0);
    }
    // Parked-root accounting transitions.
    LsLlamaRootStats st;
    st.on_snap(size_t(2600) << 20);
    assert(st.snaps == 1 && st.bytes_live == (size_t(2600) << 20) && st.bytes_peak == (size_t(2600) << 20));
    st.on_restore(true);
    st.on_restore(false);
    assert(st.noop_restores == 1 && st.restores == 1);
    st.on_drop();
    assert(st.drops == 1 && st.bytes_live == 0 && st.bytes_peak == (size_t(2600) << 20));
    st.on_reject_oom();
    assert(st.rejected_oom == 1);
}

static void test_parked_root_image_releases_and_reuses() {
    LsLlamaRootImage img;
    assert(img.reserve(size_t(8) << 20) && img.cap == (size_t(8) << 20));
    img.len = img.cap;
    const uint8_t * block = img.data.get();
    // A smaller image reuses the block, and the old one is no longer restorable.
    assert(img.reserve(size_t(1) << 20) && img.data.get() == block && img.len == 0);
    img.len = size_t(1) << 20;
    img.release();
    assert(!img.data && img.cap == 0 && img.len == 0);
    // A host that cannot supply the block refuses instead of throwing.
    assert(img.reserve(4096));
    img.len = 4096;
    assert(!img.reserve(SIZE_MAX / 4) && !img.data && img.cap == 0 && img.len == 0);
}

int main() {
    test_kv_type_parsing_and_names();
    test_kv_byte_reduction_240k();
    test_iq4_xs_detection();
    test_exactness_and_flash_attn_gates();
    test_parked_root_240k_budget_and_accounting();
    test_parked_root_image_releases_and_reuses();
    std::puts("test_llama_kv: all tests passed");
    return 0;
}
