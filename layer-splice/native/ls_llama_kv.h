// KV cache precision, IQ4_XS detection, parked-root 240K snapshot budgeting,
// and exactness gate safety helpers for ls-worker-llamacpp.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <new>
#include <sstream>
#include <string>

constexpr int LS_GGUF_FTYPE_IQ4_XS = 30;
constexpr size_t LS_LLAMA_DEFAULT_ROOT_CAP = size_t(8) << 30; // 8 GiB ceiling for 240K parked roots
constexpr size_t LS_LLAMA_LEGACY_GROW_FLOOR = size_t(1) << 30;

enum class LsLlamaKvType : int {
    F16  = 0,
    Q8_0 = 1,
    BF16 = 2,
    F32  = 3,
    Q4_0 = 4,
    Q4_1 = 5,
    Q5_0 = 6,
    Q5_1 = 7,
};

inline bool ls_llama_parse_kv_type(const char * raw, LsLlamaKvType & out) {
    if (!raw || !raw[0]) return false;
    std::string s;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p)
        s.push_back(static_cast<char>(std::tolower(*p)));
    if (s == "f16" || s == "fp16") { out = LsLlamaKvType::F16; return true; }
    if (s == "q8_0" || s == "int8" || s == "q8") { out = LsLlamaKvType::Q8_0; return true; }
    if (s == "bf16") { out = LsLlamaKvType::BF16; return true; }
    if (s == "f32" || s == "fp32") { out = LsLlamaKvType::F32; return true; }
    if (s == "q4_0") { out = LsLlamaKvType::Q4_0; return true; }
    if (s == "q4_1") { out = LsLlamaKvType::Q4_1; return true; }
    if (s == "q5_0") { out = LsLlamaKvType::Q5_0; return true; }
    if (s == "q5_1") { out = LsLlamaKvType::Q5_1; return true; }
    return false;
}

inline const char * ls_llama_kv_type_name(LsLlamaKvType t) {
    switch (t) {
        case LsLlamaKvType::F16:  return "f16";
        case LsLlamaKvType::Q8_0: return "q8_0";
        case LsLlamaKvType::BF16: return "bf16";
        case LsLlamaKvType::F32:  return "f32";
        case LsLlamaKvType::Q4_0: return "q4_0";
        case LsLlamaKvType::Q4_1: return "q4_1";
        case LsLlamaKvType::Q5_0: return "q5_0";
        case LsLlamaKvType::Q5_1: return "q5_1";
    }
    return "f16";
}

inline bool ls_llama_kv_is_quantized(LsLlamaKvType t) {
    return t == LsLlamaKvType::Q8_0 || t == LsLlamaKvType::Q4_0 ||
           t == LsLlamaKvType::Q4_1 || t == LsLlamaKvType::Q5_0 ||
           t == LsLlamaKvType::Q5_1;
}

// llama.cpp requires Flash Attention when the V cache is quantized.
inline bool ls_llama_kv_needs_flash_attn(LsLlamaKvType /*tk*/, LsLlamaKvType tv) {
    return ls_llama_kv_is_quantized(tv);
}

// LSP1 KV wire transfer (chan_kv / chan_kv_in) serializes unquantized bf16 rows.
// Refuse quantized KV alongside KV wire transfer so exactness cannot silently drift.
inline bool ls_llama_kv_wire_compatible(LsLlamaKvType tk, LsLlamaKvType tv,
                                        bool has_kv_out, bool has_kv_in) {
    if (!has_kv_out && !has_kv_in) return true;
    return !ls_llama_kv_is_quantized(tk) && !ls_llama_kv_is_quantized(tv);
}

// Exact GGML tensor bytes for one K or V plane across attention layers.
// Returns 0 on invalid geometry or unaligned quantized head_dim.
inline uint64_t ls_llama_kv_plane_bytes(int n_attn_layers, int n_kv_heads, int head_dim,
                                        int n_ctx, LsLlamaKvType t) {
    if (n_attn_layers <= 0 || n_kv_heads <= 0 || head_dim <= 0 || n_ctx <= 0) return 0;
    uint64_t blck = 1, type_sz = 2;
    switch (t) {
        case LsLlamaKvType::F32:  blck = 1;  type_sz = 4;  break;
        case LsLlamaKvType::F16:  blck = 1;  type_sz = 2;  break;
        case LsLlamaKvType::BF16: blck = 1;  type_sz = 2;  break;
        case LsLlamaKvType::Q8_0: blck = 32; type_sz = 34; break;
        case LsLlamaKvType::Q5_1: blck = 32; type_sz = 24; break;
        case LsLlamaKvType::Q5_0: blck = 32; type_sz = 22; break;
        case LsLlamaKvType::Q4_1: blck = 32; type_sz = 20; break;
        case LsLlamaKvType::Q4_0: blck = 32; type_sz = 18; break;
    }
    if (blck > 1 && (static_cast<uint64_t>(head_dim) % blck) != 0) return 0;
    const uint64_t row_bytes = (static_cast<uint64_t>(head_dim) / blck) * type_sz;
    return static_cast<uint64_t>(n_attn_layers) * static_cast<uint64_t>(n_kv_heads) *
           static_cast<uint64_t>(n_ctx) * row_bytes;
}

inline uint64_t ls_llama_kv_total_bytes(int n_attn_layers, int n_kv_heads,
                                        int head_dim_k, int head_dim_v, int n_ctx,
                                        LsLlamaKvType tk, LsLlamaKvType tv) {
    const uint64_t kb = ls_llama_kv_plane_bytes(n_attn_layers, n_kv_heads, head_dim_k, n_ctx, tk);
    const uint64_t vb = ls_llama_kv_plane_bytes(n_attn_layers, n_kv_heads, head_dim_v, n_ctx, tv);
    if (!kb || !vb) return 0;
    return kb + vb;
}

inline bool ls_llama_is_iq4_xs_ftype(int ftype) {
    return ftype == LS_GGUF_FTYPE_IQ4_XS;
}

inline bool ls_llama_is_iq4_xs_name(const char * raw) {
    if (!raw || !raw[0]) return false;
    std::string s;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p)
        s.push_back(static_cast<char>(std::tolower(*p)));
    return s.find("iq4_xs") != std::string::npos || s.find("iq4-xs") != std::string::npos;
}

// Host RAM ceiling for a single parked-root snapshot (LSP1_ROOT_SNAP).
// Preserves at least min(10 GiB, MemTotal / 4) for the OS and caps at max_cap_bytes
// (default 8 GiB so 240K q8_0 parked roots fit cleanly without risking host OOM).
inline size_t ls_llama_host_root_limit(std::istream & meminfo, size_t fallback_limit,
                                       size_t max_cap_bytes = LS_LLAMA_DEFAULT_ROOT_CAP) {
    uint64_t avail_kb = 0, total_kb = 0;
    bool has_avail = false, has_total = false;
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.compare(0, 13, "MemAvailable:") == 0) {
            std::istringstream row(line);
            std::string key, unit;
            if (row >> key >> avail_kb >> unit && unit == "kB") has_avail = true;
        } else if (line.compare(0, 9, "MemTotal:") == 0) {
            std::istringstream row(line);
            std::string key, unit;
            if (row >> key >> total_kb >> unit && unit == "kB") has_total = true;
        }
    }
    if (!has_avail) return std::min(fallback_limit, max_cap_bytes);
    const size_t avail = static_cast<size_t>(avail_kb) * 1024;
    size_t budget = avail / 2;
    if (has_total) {
        const size_t total = static_cast<size_t>(total_kb) * 1024;
        const size_t floor_keep = std::min(size_t(10) << 30, total / 4);
        const size_t above_floor = avail > floor_keep ? avail - floor_keep : 0;
        budget = std::min(budget, above_floor);
    }
    return std::min(budget, max_cap_bytes);
}

inline bool ls_llama_root_can_admit(size_t need_bytes, size_t host_limit_bytes) {
    return need_bytes > 0 && need_bytes <= host_limit_bytes;
}

inline size_t ls_llama_snap_growth_cap(size_t need_bytes, size_t host_limit_bytes) {
    if (host_limit_bytes == 0 || need_bytes > host_limit_bytes) return 0;
    return std::min(host_limit_bytes, std::max(need_bytes, LS_LLAMA_LEGACY_GROW_FLOOR));
}

// Host bytes of one parked root. At 240K that is gigabytes, so a dropped image goes back to the OS and
// growing frees the old block before taking the new one: the budget above admits one image, not two.
struct LsLlamaRootImage {
    std::unique_ptr<uint8_t[]> data;
    size_t cap = 0;
    size_t len = 0;  // 0 = nothing parked

    void release() {
        data.reset();
        cap = len = 0;
    }
    // Room for `need` bytes, or false when the host has none. Whatever was parked is gone either way.
    bool reserve(size_t need) {
        len = 0;
        if (need <= cap) return true;
        release();
        data.reset(new (std::nothrow) uint8_t[need]);
        if (!data) return false;
        cap = need;
        return true;
    }
};

struct LsLlamaRootStats {
    uint64_t snaps = 0;
    uint64_t restores = 0;
    uint64_t noop_restores = 0;
    uint64_t drops = 0;
    uint64_t rejected_oom = 0;
    size_t bytes_live = 0;
    size_t bytes_peak = 0;

    void on_snap(size_t bytes) {
        ++snaps;
        bytes_live = bytes;
        if (bytes > bytes_peak) bytes_peak = bytes;
    }
    void on_restore(bool noop) {
        if (noop) ++noop_restores;
        else ++restores;
    }
    void on_drop() {
        ++drops;
        bytes_live = 0;
    }
    void on_reject_oom() {
        ++rejected_oom;
    }
};

#ifdef GGML_API
inline ggml_type ls_llama_kv_to_ggml(LsLlamaKvType t) {
    switch (t) {
        case LsLlamaKvType::F16:  return GGML_TYPE_F16;
        case LsLlamaKvType::Q8_0: return GGML_TYPE_Q8_0;
        case LsLlamaKvType::BF16: return GGML_TYPE_BF16;
        case LsLlamaKvType::F32:  return GGML_TYPE_F32;
        case LsLlamaKvType::Q4_0: return GGML_TYPE_Q4_0;
        case LsLlamaKvType::Q4_1: return GGML_TYPE_Q4_1;
        case LsLlamaKvType::Q5_0: return GGML_TYPE_Q5_0;
        case LsLlamaKvType::Q5_1: return GGML_TYPE_Q5_1;
    }
    return GGML_TYPE_F16;
}
#endif
