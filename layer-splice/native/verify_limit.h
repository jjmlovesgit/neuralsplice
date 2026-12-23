#pragma once

// Rows one VERIFY pass may decode before any startup calibration raises it. 0 = the whole record.
// A batched pass can round differently from the one-row passes of plain greedy decode, so a GPU starts
// at 1 and only a check that finds no differing logit may raise it. That covers Metal, which has no
// such check yet. CPU repack switches GEMV to GEMM at 4 rows. Vulkan keeps its unchecked 0.
inline int ls_start_verify_limit(bool cpu_only, bool cuda, bool vulkan) {
    if (cpu_only) return 3;
    return vulkan && !cuda ? 0 : 1;
}
