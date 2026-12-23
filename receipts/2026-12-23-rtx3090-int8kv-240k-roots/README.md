# RTX 3090: 240K parked roots on q8_0 KV, exact and released

`ls-worker-llamacpp` on real IQ4_XS weights with a q8_0 KV cache. A 245,760-token root was parked with `ROOT_SNAP`,
restored between suffixes, then dropped. "main" is `f615eb9`; "fix" is the commit that adds this receipt.

| model | worker | root tokens | root size | identical to cold | prefill again (median) | restore (median) | private memory: seeded / parked / dropped / reset |
|---|---|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B (dense) | fix | 245,760 | 4,082 MiB | 320/320 | 90.7 s | 1.13 s | 346 / 4,429 / 346 / 346 MiB |
| Llama-3.2-1B (dense) | main | 245,760 | 4,082 MiB | 320/320 | 73.1 s | 0.71 s | 346 / 4,429 / **4,429** / **4,429** MiB |
| Qwen3.5-0.8B (hybrid) | fix | 245,760 | 1,554 MiB | 320/320 | 28.2 s | 0.43 s | 1,826 / 3,382 / 300 / 300 MiB |

At 4,096 tokens all six runs were also exact. There a q8_0 root is 0.53x the f16 size on Llama and 0.67x on Qwen, whose
recurrent state is not quantized.

## Method

- `layer-splice/native/test_root_kv_live.py`; one JSON per run beside this file. Passing was defined before the runs: every
  position equal, restore refused after `ROOT_DROP` and after RESET, and memory back to its seeded level after both.
- The cold worker has prefix reuse off (`LS_LCP=0`) and prefills the whole root for each of three suffixes. Each comparison is
  the argmax of 32 suffix rows plus 48 greedy tokens; four suffix visits per run.
- Token ids are this repository's own Markdown and source files at `f615eb9`, not a synthetic pattern.
- llama.cpp `fb8774a7` with `llama-cuda-verify.patch`, all layers on the GPU, driver 595.112.07.
- Weights: `bartowski/Llama-3.2-1B-Instruct-GGUF` (sha256 `69e85c87...`), `unsloth/Qwen3.5-0.8B-GGUF` (sha256 `619917ae...`).

## Limits

- Small models, chosen to fit in the 8 GB another server left free on the card. This does not show a 27B or 35B model at 240K.
- That server took traffic during the runs, so the times are rough: do not compare them between workers. The unpatched Llama
  run was the faster one and started on an idle card (0% busy, against 18% for the fixed one). The fix does not change the
  prefill or restore path. The token comparison is not affected by load.
- Llama-3.2-1B is trained to 131,072 tokens. Past that its text is poor, but the comparison of equal inputs still holds.
- "Identical" is q8_0 against q8_0. It does not say that q8_0 and f16 choose the same tokens.
- The unpatched Qwen run at 4,096 tokens passes the memory check only because its 44 MiB root is smaller than the prefix
  checkpoint that a restore frees.
- Qwen's seeded figure includes a 240K prefix checkpoint the worker keeps for hybrid models. A restore frees it.
- Strata's INT8 KV (`ls-worker-strata-q4 --kv-int8`) was not run. The 240K Strata run in `docs/BENCHMARKS.md` peaked at
  22,906 MiB, so it needs the whole card.
