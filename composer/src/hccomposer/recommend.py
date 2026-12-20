"""Hardware-aware engine recommendations.

`probe_host` names the silicon; the matrix below names the engines our
receipts, Tier-1 smoke CI and upstream-published measurements rank
fastest per (hardware class, model family) pair. `recommend` compares
that matrix against the engines discovery actually sees and reports
what would be materially faster — it never installs anything itself;
`splice engines install` is the explicit opt-in for that.

Evidence labels, most to least authoritative:

- "receipt"  — a parity/benchmark receipt in this repo
- "tier1"    — Tier-1 in layer-splice/ENGINE-MATRIX.md (live smoke CI)
- "upstream" — the engine's own published numbers; not our measurement
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from hccomposer.hardware import HostInventory

Evidence = Literal["receipt", "tier1", "upstream"]
Kind = Literal["brew", "pip", "manual"]

# The hint only names a number we stand behind: a quantified gain of at
# least this ratio in the matrix. Qualitative "faster" rows list under
# `engines recommend` but stay silent at startup.
MATERIAL_GAIN = 1.3

INSTALL_TIMEOUT_S = 900
PROBE_WAIT_S = 20.0


@dataclass(frozen=True)
class InstallSpec:
    """One engine's opt-in install path.

    kind="manual" prints pinned upstream steps and refuses to run them —
    there is no silent path. brew/pip steps run through the package
    manager, whose own integrity checks cover the payload; a future
    direct-download kind carries a pinned sha256 for the same reason.
    `launch` is the serve command the user runs afterwards; `verify_port`
    is where a self-started server answers for the re-profile probe.
    """

    kind: Kind
    commands: tuple[tuple[str, ...], ...] = ()
    manual_steps: tuple[str, ...] = ()
    launch: str = ""
    verify_port: int | None = None
    notes: str = ""


@dataclass(frozen=True)
class EngineInfo:
    family: str
    title: str
    license: str
    upstream: str
    install: InstallSpec | None
    model_families: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class RankedEngine:
    family: str
    reason: str
    evidence: Evidence
    gain: float | None = None  # expected speedup vs the portable baseline
    gain_scope: str = ""       # what the number covers, e.g. "long-prompt prefill"


@dataclass(frozen=True)
class HwClass:
    cls: str            # apple-silicon, apple-silicon-linux, nvidia-cuda, ...
    chip: str           # human label: "Apple M4 Pro", "NVIDIA GB10 (sm_121)"
    accel_note: str = ""
    gen: str = ""       # gpu generation key into the rank matrix: blackwell, ampere, ...


@dataclass(frozen=True)
class WeightFormat:
    """The weight format the target model actually ships on disk — the
    recommender reads this so a model's engine match is explained by its
    format, never guessed from the model id alone."""
    fmt: str            # ptq1-ternary, strata, mlx, gguf, safetensors, unknown
    note: str           # what was inspected, e.g. 'ptq1_0 tensor magic in weights.ptq1'
    source: str = ""    # the file/dir the verdict came from


@dataclass(frozen=True)
class FormatFit:
    """An engine that natively runs one weight format — outranks the
    generic matrix because the others cannot load the file at all.
    `hw` names the HwClass.cls values the engine actually runs on; None
    means portable. A fit that cannot run on this host's class is dropped
    before ranking — the same gate the per-class matrix applies."""
    family: str
    reason: str
    evidence: Evidence
    hw: tuple[str, ...] | None = None


# --------------------------------------------------------- weight format ---
# Order matters: check the exotic formats before the container formats a
# pack may also carry (a PTQ1_0 dir can hold a stray .safetensors config).

def _cfg_marker(head: str, key: str, value: str | None = None) -> bool:
    """Tolerant config.json key match: `"key": "value"` with any spacing —
    a minified HF config must classify the same as a pretty-printed one."""
    pat = rf'"{re.escape(key)}"\s*:\s*"{re.escape(value)}"' if value is not None \
        else rf'"{re.escape(key)}"\s*:'
    return re.search(pat, head) is not None


def detect_weight_format(path: str | Path | None) -> WeightFormat:
    """Classify a model file/dir by the weight format it actually stores.

    Reads filenames and — for safetensors — the header metadata; never
    guesses from the model id. Returns fmt="unknown" when nothing on disk
    pins a format, so callers fall back to the model-family matrix."""
    if not path:
        return WeightFormat("unknown", "no model path given")
    p = Path(path)
    if not p.exists():
        return WeightFormat("unknown", f"model path not found: {p}")

    names = [f.name.lower() for f in p.iterdir()] if p.is_dir() else [p.name.lower()]

    # PrismML PTQ1_0 ternary / Bonsai: a .ptq1* weight or a bonsai/ptq
    # marker inside config.json — only the PrismML fork decodes it.
    if any("ptq1" in n or "ptq_1" in n for n in names):
        return WeightFormat("ptq1-ternary", "PTQ1_0 ternary weight file on disk",
                            str(p))
    cfg = p / "config.json" if p.is_dir() else (p if p.name == "config.json" else None)
    if cfg is not None and cfg.is_file():
        try:
            head = cfg.read_text(errors="replace")[:1 << 16].lower()
        except OSError:
            head = ""
        if ("ptq1" in head or "bonsai" in head
                or _cfg_marker(head, "quantization", "ternary")):
            return WeightFormat("ptq1-ternary",
                                "PTQ1_0/Bonsai marker in config.json", str(cfg))
        if _cfg_marker(head, "model_type", "strata") or "strata_checkpoint" in head:
            return WeightFormat("strata", "Strata checkpoint manifest in config.json",
                                str(cfg))

    # A sealed Sushi pack carries upstream's .sushi-pull.json manifest —
    # checked before the safetensors rules because packs hold safetensors
    # weights inside a layout only the Sushi runtime decodes.
    if any(n == ".sushi-pull.json" for n in names):
        return WeightFormat("sushi-stq", "sealed Sushi pack (.sushi-pull.json) on disk",
                            str(p))

    if any(n == "strata.json" or n == "checkpoint.strata" or n.endswith(".strata") for n in names):
        return WeightFormat("strata", "Strata checkpoint file on disk", str(p))

    if any(n.endswith(".gguf") for n in names):
        return WeightFormat("gguf", "GGUF container on disk", str(p))

    if any(n.endswith(".safetensors") for n in names):
        # An MLX community pack ships weights + a model.safetensors.index
        # under an mlx-style dir; config.json names quant_method 'mlx'.
        if cfg is not None and cfg.is_file():
            try:
                head = cfg.read_text(errors="replace")[:1 << 16].lower()
            except OSError:
                head = ""
            if _cfg_marker(head, "quant_method", "mlx") or "mlx-" in (p.name.lower()):
                return WeightFormat("mlx", "safetensors with MLX pack markers", str(p))
        return WeightFormat("safetensors", "safetensors weights on disk", str(p))

    if p.is_dir() and (p / "weights.safetensors").exists():
        return WeightFormat("safetensors", "safetensors weights on disk", str(p))
    return WeightFormat("unknown", f"no recognizable weight format under {p}")


# A format the generic engines cannot load names its native runtime
# first — the match is explained by the format, not the model family.
_FORMAT_RANK: dict[str, tuple[FormatFit, ...]] = {
    "ptq1-ternary": (
        FormatFit(
            "prism",
            "PTQ1_0 ternary weights need the PrismML llama.cpp fork — stock "
            "llama.cpp/vLLM/SGLang cannot decode the 1.58-bit format; the fork "
            "also ships the built-in MTP the pack expects",
            "upstream",
        ),
        FormatFit(
            "tqllm",
            "C++ engine with TurboQuant/FITQ ternary decode on CUDA+Metal",
            "upstream",
            hw=("apple-silicon", "nvidia-cuda"),
        ),
    ),
    "strata": (
        FormatFit(
            "strata",
            "a Strata checkpoint runs only on the Strata launcher — its "
            "manifest + layer sharding is not a GGUF/safetensors layout",
            "tier1",
            hw=("nvidia-cuda",),
        ),
    ),
    "sushi-stq": (
        FormatFit(
            "sushi",
            "a sealed Sushi STQ/EXL3 pack runs only on the Sushi Cooler "
            "runtime — its pull manifest + pack layout is not GGUF/MLX",
            "upstream",
            hw=("apple-silicon",),
        ),
    ),
    "mlx": (
        FormatFit(
            "mlx-serve",
            "MLX-pack safetensors run natively on the Metal mlx-serve family plugins",
            "tier1",
            hw=("apple-silicon",),
        ),
        FormatFit(
            "omlx",
            "oMLX continuous-batches MLX packs on Apple Silicon Metal",
            "upstream",
            hw=("apple-silicon",),
        ),
    ),
    "gguf": (
        FormatFit(
            "llamacpp",
            "GGUF is llama.cpp's native container — zero-copy load, every backend",
            "tier1",
        ),
        FormatFit(
            "ik-llamacpp",
            "ik_llama.cpp is a llama.cpp fork that serves the same GGUF "
            "container with its own CUDA/CPU quant paths",
            "upstream",
        ),
    ),
    "safetensors": (
        FormatFit(
            "vllm",
            "safetensors is vLLM's native HF layout — paged serving on CUDA",
            "upstream",
            hw=("nvidia-cuda",),
        ),
        FormatFit(
            "sglang",
            "SGLang serves safetensors HF dirs with radix-cached batching",
            "tier1",
            hw=("nvidia-cuda",),
        ),
    ),
}


@dataclass(frozen=True)
class Recommendation:
    engine: str
    title: str
    model_family: str
    reason: str
    evidence: Evidence
    gain: float | None
    gain_scope: str
    installable: bool
    install_command: str


# ---------------------------------------------------------------- catalog ---

ENGINE_CATALOG: dict[str, EngineInfo] = {
    "llamacpp": EngineInfo(
        "llamacpp", "llama.cpp", "MIT", "ggml-org/llama.cpp",
        InstallSpec(
            kind="brew",
            commands=(("brew", "install", "llama.cpp"),),
            launch="llama-server -m MODEL.gguf --port 8080",
            verify_port=8080,
            notes="brew covers macOS and Linuxbrew; elsewhere build upstream",
        ),
        ("*",), note="portable baseline on every backend",
    ),
    "ollama": EngineInfo(
        "ollama", "Ollama", "MIT", "ollama/ollama",
        InstallSpec(
            kind="brew",
            commands=(("brew", "install", "ollama"),),
            launch="ollama serve",
            verify_port=11434,
            notes="brew formula covers macOS and Linuxbrew; elsewhere "
                  "https://ollama.com/install.sh. `ollama pull MODEL` fetches "
                  "weights into Ollama's own store — it does not serve a GGUF path",
        ),
        ("*",),
        note="llama.cpp + MLX cores behind an OpenAI-compatible API on :11434",
    ),
    "ik-llamacpp": EngineInfo(
        "ik-llamacpp", "ik_llama.cpp", "MIT", "ikawrakow/ik_llama.cpp",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "git clone https://github.com/ikawrakow/ik_llama.cpp && cd ik_llama.cpp",
                "cmake -B build -DGGML_CUDA=ON && cmake --build build -j "
                "(CUDA; -DGGML_VULKAN=ON for Vulkan, or no flag for CPU)",
                "serve: ./build/bin/llama-server -m MODEL.gguf --port 8080",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="llama.cpp fork focused on CPU/CUDA inference of GGUF quants "
             "(IQ/K-quants); its /props answers like llama.cpp",
    ),
    "omlx": EngineInfo(
        "omlx", "oMLX", "MIT", "jundot/omlx",
        InstallSpec(
            kind="brew",
            commands=(
                ("brew", "tap", "jundot/omlx", "https://github.com/jundot/omlx"),
                ("brew", "install", "jundot/omlx/omlx"),
            ),
            launch="omlx serve --model MODEL --port 8234",
            verify_port=8234,
            notes="upstream ships no PyPI package: Homebrew (no custom kernels, "
                  "which need full Xcode), the macOS app, or `make install` from source",
        ),
        ("*",),
        note="continuous batching + paged SSD prefix cache, macOS Metal",
    ),
    "omarchy-mlx": EngineInfo(
        "omarchy-mlx", "mlx-omarchy", "MIT", "mlx-omarchy",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Apple Silicon on Linux (Arch or Omarchy, M1-class Mac or M2 Max): download "
                "https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/install.sh, read it, then run it "
                "(it checks the wheel against the release SHA256SUMS and needs Python 3.14 on aarch64)",
                "Other Vulkan 1.3 GPUs, a development path: git clone https://github.com/joshuaswarren/omarchy-mlx "
                "&& ./scripts/run-on-your-hardware.sh, then export MLX_OMARCHY_ALLOW_NON_APPLE=1",
                "check: mlx-omarchy-info; serve: mlx-omarchy-serve serve MODEL "
                "(`--help` shows the port; splice looks on :8080 and :8085); "
                "details: docs/INSTALL.md in the repository",
            ),
            verify_port=8085,
        ),
        ("*",), note="Vulkan/Honeykrisp + ANE-region paths on Asahi",
    ),
    "mlx-serve": EngineInfo(
        "mlx-serve", "mlx-serve", "MIT", "ddalcu/mlx-serve",
        InstallSpec(
            kind="brew",
            commands=(
                ("brew", "tap", "ddalcu/mlx-serve", "https://github.com/ddalcu/mlx-serve"),
                ("brew", "trust", "ddalcu/mlx-serve"),
                ("brew", "install", "mlx-serve"),
            ),
            launch="mlx-serve --model MODEL --serve --port 8080",
            verify_port=8080,
            notes="brew formula covers the macOS CLI server (`--cask mlx-serve` "
                  "for the app); Linux/Windows ship release binaries — see "
                  "docs/building.md upstream",
        ),
        ("qwen3", "qwen35", "qwen3-next", "qwen4exp", "deepseek_v41", "inkling"),
        note="Tier-1 native Metal; family plugin table serves the Qwen lines + "
             "DeepSeek-V4.1 (ddalcu lossless pack: FP4 experts, FP8 trunk, "
             "288 GB resident + 189 GB Engram streamed from internal SSD; 512 GB Mac). "
             "Inkling-2-Mini DFlash2 is capability-probed: delegation fires only "
             "when the server advertises native speculation (hccomposer.native_draft)",
    ),
    "sushi": EngineInfo(
        "sushi", "Sushi", "MIT", "beamivalice/sushi",
        InstallSpec(
            kind="brew",
            commands=(("brew", "install", "beamivalice/tap/sushi"),),
            launch="sushi serve --model PACK",
            verify_port=12345,
            notes="Apple Silicon M1+, macOS 26.2+ only — the brew tap is the "
                  "only packaged install. `sushi pull <alias>` fetches STQ/EXL3 "
                  "packs into ~/.sushi/models; it does not serve GGUF or "
                  "safetensors",
        ),
        ("*",),
        note="Zig/Metal Sushi Cooler engine (mlx-serve fork) for low-bit STQ "
             "packs; OpenAI-compatible on :12345 — the sealed-pack format fit, "
             "not the model family, is what gates it",
    ),
    "vllm": EngineInfo(
        "vllm", "vLLM", "Apache-2.0", "vllm-project/vllm",
        InstallSpec(
            kind="pip",
            commands=(("pipx", "install", "vllm"),),
            launch="vllm serve MODEL --port 8000",
            verify_port=8000,
        ),
        ("*",), note="paged continuous batching; strongest CUDA serving path",
    ),
    "sglang": EngineInfo(
        "sglang", "SGLang", "Apache-2.0", "sgl-project/sglang",
        InstallSpec(
            kind="pip",
            commands=(("pipx", "install", "sglang[all]"),),
            launch="sglang serve --model-path MODEL --port 8000",
            verify_port=8000,
        ),
        ("*",), note="radix-cached serving; Tier-1 CUDA adapter",
    ),
    "omarchy-ane": EngineInfo(
        "omarchy-ane", "omarchy-ane", "unverified", "omarchy-ane",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "ANE session stack: see engine installation documentation",
                "serve: ane-session --model MODEL --port 8100",
            ),
            verify_port=8100,
        ),
        ("qwen38",), note="ANE MLP assist, bit-exact parity on Asahi H13/T6001",
    ),
    "strata": EngineInfo(
        "strata", "Strata", "MIT", "Niko1221/Strata",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Linux or Mac: download https://github.com/Niko1221/Strata/releases/latest/download/install.sh, "
                "read it, then run it with sh (upstream's documented install; source build: docs/SOURCE_INSTALL.md)",
                "strata launch   (prompts to download and start a model; `strata connect` shows the endpoint setup)",
            ),
            verify_port=8200,
        ),
        ("qwen4exp",), note="qwen4exp CUDA path, parity receipt on GB10",
    ),
    "merlin": EngineInfo(
        "merlin", "Merlin", "Apache-2.0", "existential-birds/merlin",
        None, ("*",), note="target engine in flight — see docs/target-engine-merlin.md",
    ),
    "bare": EngineInfo(
        "bare", "BARE", "Apache-2.0", "thefullctx/bare-engine",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "clone github.com/thefullctx/bare-engine and build with cargo build --release",
                "serve: bare serve MODEL_DIR --fp8-dense --ssd-cache-dir ~/.cache/bare/ssd",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="pure-Rust sm_121a runtime for GB10 (DGX Spark, Ascent GX10); "
             "upstream Qwen4-35B-A3B: 2,429 tok/s 32K cold prefill, 136.4 tok/s code decode",
    ),
    "tensorfold": EngineInfo(
        "tensorfold", "TensorFold", "Apache-2.0", "ashhart/TensorFold",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "macOS, Apple Silicon: brew install ashhart/tensorfold/tensorfold (`splice init --install` runs it)",
                "Linux (aarch64 or x86_64 NVIDIA, glibc 2.28+, driver R580+): the checksum-verified release archive in "
                "the README of github.com/ashhart/TensorFold; Linux AMD ROCm/HIP and Windows: its docs/quickstart.md",
                "serve: export TENSORFOLD_API_KEY=<any nonempty key> && tensorfold start "
                "(`tensorfold start --check` first picks a model that fits and asks before downloading it)",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="Zig engine (v1.4.7+), Metal/CUDA/HIP/Vulkan kernels, OpenAI API on :8080 by default; supports "
             "--myelin / --myelin-day0 kernel synthesis, LBF11 lossless BF16 packing, native MTP/DFlash2, "
             "prefix caching, spec_arbiter, and auto_serve_tuner. NeuralSplice probes live capabilities and "
             "delegates native speculation/autotuning with zero conflict; its own supported-models table "
             "decides what runs where (`tensorfold models`). The in-repo LSP1 worker covers Qwen3.5 Metal "
             "partial execution and refuses drafts (no MTP head), so its speed under NeuralSplice is unmeasured",
    ),
    "tqllm": EngineInfo(
        "tqllm", "tqLLM", "Apache-2.0", "turbo-tan/tqllm",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "git clone https://github.com/turbo-tan/tqllm && cd tqllm",
                "cmake -B build -DTQLLM_BACKEND=auto && cmake --build build -j",
                "serve: tqllm serve --model MODEL --port 8500  (OpenAI-compatible)",
            ),
            verify_port=8500,
        ),
        ("qwen4", "inkling", "gemma", "nemotron-h"),
        note="C++ Metal+CUDA engine; TurboQuant + FITQ 1.0 quant formats",
    ),
    "plasm": EngineInfo(
        "plasm", "Plasm", "MIT", "powderluv/plasm",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "clone github.com/powderluv/plasm and build the bare-metal gfx1201/gfx1151 kernels (NASM toolchain, Linux /dev/kfd)",
                "serve: python3 -I shim/serve/plasm_openai.py --engine $E (OpenAI API on 127.0.0.1:18563)",
            ),
            verify_port=18563,
        ),
        ("qwen3", "qwen4"),
        note="self-evolving bare-metal + /dev/kfd engine for RDNA4 gfx1201 and Strix Halo gfx1151; "
             "PLL hot-swaps profiled kernels in <1 ms; upstream reports 462 tok/s EXL3-INT8 on R9700",
    ),
    "prism": EngineInfo(
        "prism", "PrismML llama.cpp", "MIT", "PrismML/llama.cpp",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "build the PrismML llama.cpp fork (prism-b12368+): "
                "git clone https://github.com/PrismML/llama.cpp && cmake -B build && cmake --build build -j",
                "serve: llama-server -m MODEL.PTQ1_0 --port 8080",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="llama.cpp fork that executes PTQ1_0 ternary (Bonsai) weights + built-in MTP; "
             "stock llama.cpp cannot decode the 1.58-bit weight format",
    ),
    "betelgeuse": EngineInfo(
        "betelgeuse", "Betelgeuse", "MIT", "Betelgeuse-AI/Betelgeuse",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Linux x86-64, NVIDIA SM86 (Ampere) only for the published binary: "
                "download the release tarball from github.com/Betelgeuse-AI/Betelgeuse/releases "
                "(SHA256SUMS.txt ships alongside) or run its install.sh after reading it",
                "serve: betelgeuse serve MODEL --port 8080  (OpenAI-compatible + /betelgeuse dashboard; "
                "raw engine: bel-server -m MODEL.gguf ...)",
            ),
            verify_port=8080,
        ),
        ("qwen4exp", "qwen4", "inkling"),
        note="llama.cpp fork tuned for consumer GPUs: unified VMM expert bank, BasinKV "
             "host-backed NVFP4 KV, DFlash2 MXFP4 draft (sagittarius-a) for Qwen4-35B-A3B; "
             "release binary is SM86-only, other SKUs compile-only",
    ),
    "yasakani": EngineInfo(
        "yasakani", "YASAKANI", "Apache-2.0", "yasakani-dev/yasakani",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Source build only — NeuralSplice never fetches the prebuilt Windows DLLs. "
                "git clone https://github.com/yasakani-dev/yasakani && cd yasakani, then follow "
                "BUILDING.md: Linux CUDA (sm_70/86/89/120/120a), experimental HIP (gfx1100/1200/1151), "
                "or Vulkan; the browser quickstart (`./START.sh`) downloads a yasakani-format model",
                "serve: python -m yasakani serve binds the OpenAI+Anthropic API on 127.0.0.1:8765 "
                "(one request at a time; `--device N` picks the GPU, `--max-ctx` sizes the RotG4 KV)",
            ),
            verify_port=8765,
        ),
        ("qwen4exp", "qwen4", "qwen38", "inkling", "gemma"),
        note="single-GPU C++/CUDA engine for Qwen3.8-27B / Qwen4-35B-A3B (Inkling-2 Mini, Gemma 4 31B "
             "experimental): 4-bit RotG4 KV + opt-in CUDA VMM dynamic KV (YSKN_Q4_DYNAMIC_KV), in-engine "
             "Q8 DFlash2 tree-8 / specx wide-copy speculation, OpenAI+Anthropic API on :8765 with live "
             "draft_accept_rate telemetry in /health. NeuralSplice delegates speculation to it "
             "(double-speculation guard); a native LSP1 worker is still the missing wire",
    ),
}

# ---------------------------------------------------------------- matrix ----
# Ranked fastest-first per (hardware class, model family). "*" is the
# fallback row. Every gain number cites its evidence; guesses are banned —
# a row without a defensible number carries gain=None and never prints
# the startup hint.

_MATRIX: dict[str, dict[str, tuple[RankedEngine, ...]]] = {
    "apple-silicon": {
        "inkling": (
            RankedEngine(
                "mlx-serve",
                "Tier-1 native Metal; native Inkling-2-Mini DFlash2 is capability-probed — "
                "delegation fires only when the server advertises it",
                "upstream",
            ),
            RankedEngine(
                "tensorfold", "v1.4.7+ native MTP/DFlash2 with zero-conflict delegation", "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "deepseek_v41": (
            RankedEngine(
                "mlx-serve", "Tier-1 native Metal engine; runs the ddalcu lossless pack in stock mlx-serve",
                "upstream",
            ),
            RankedEngine(
                "omlx", "continuous batching; oMLX path needs Engram SSD offload on for the 189 GB tables",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "*": (
            RankedEngine(
                "omlx",
                "continuous batching + SSD prefix cache; the measured multi-request winner on Metal",
                "upstream",
            ),
            RankedEngine(
                "tqllm",
                "upstream reports ~1.45x long-prompt prefill on M5 Pro via FFN split to the ANE",
                "upstream", gain=1.45, gain_scope="long-prompt prefill (M5 Pro)",
            ),
            RankedEngine(
                "mlx-serve", "Tier-1 native Metal engine", "tier1",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "moe": (
            RankedEngine(
                "omlx", "continuous batching over Metal; MoE memory-bandwidth efficient",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
    },
    "apple-silicon-linux": {
        "*": (
            RankedEngine(
                "omarchy-mlx", "Vulkan/Honeykrisp build; only Linux-Apple GPU path with parity receipts",
                "receipt",
            ),
            RankedEngine("llamacpp", "Vulkan path", "tier1"),
        ),
        "inkling": (
            RankedEngine(
                "omarchy-mlx",
                "mlx-lm inkling2-dflash2 patch drafts in-process; delegation is capability-probed, "
                "never assumed — a server that advertises nothing keeps `splice up`'s own drafter",
                "upstream",
            ),
            RankedEngine(
                "tensorfold", "v1.4.7+ native MTP/DFlash2 with zero-conflict delegation", "upstream",
            ),
            RankedEngine("llamacpp", "Vulkan path", "tier1"),
        ),
    },
    "nvidia-cuda": {
        "*": (
            RankedEngine(
                "vllm", "paged continuous batching; ~2x serving throughput vs llama.cpp on CUDA (upstream benches)",
                "upstream", gain=2.0, gain_scope="batched CUDA serving throughput vs llama.cpp",
            ),
            RankedEngine("sglang", "Tier-1 CUDA adapter", "tier1"),
            RankedEngine(
                "tqllm", "TurboQuant C++ path for Qwen4/Inkling/Gemma/Nemotron-H",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "inkling": (
            RankedEngine(
                "tensorfold", "v1.4.7+ native MTP/DFlash2 on CUDA with zero-conflict delegation", "upstream",
            ),
            RankedEngine(
                "betelgeuse", "DFlash2 MXFP4 draft (sagittarius-a) for Qwen4-35B-A3B targets; SM86 binary", "upstream",
            ),
            RankedEngine(
                "llamacpp",
                "native --spec-type draft-dflash2 measured 1.304x/1.298x plain on DGX Spark GB10",
                "receipt", gain=1.304, gain_scope="GB10 DFlash2 managed decode vs plain (held-out, ABBA)",
            ),
        ),
        "blackwell": (
            RankedEngine(
                "vllm", "paged continuous batching; ~2x serving throughput vs llama.cpp on CUDA (upstream benches)",
                "upstream", gain=2.0, gain_scope="batched CUDA serving throughput vs llama.cpp",
            ),
            RankedEngine("sglang", "Tier-1 CUDA adapter", "tier1"),
            RankedEngine(
                "tqllm", "TurboQuant C++ path for Qwen4/Inkling/Gemma/Nemotron-H",
                "upstream",
            ),
            RankedEngine(
                "bare", "GB10-only pure-Rust sm_121a runtime (DGX Spark, Ascent GX10)",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "ampere": (
            # SM86 is Betelgeuse's published Tier-1 target; _supports() keeps
            # it to the Qwen4/Inkling families it actually accelerates.
            RankedEngine(
                "betelgeuse",
                "Qwen4-35B-A3B specialist: VMM expert bank + BasinKV NVFP4 host KV + "
                "DFlash2 draft; upstream-validated on RTX 30-series SM86",
                "upstream",
            ),
            RankedEngine(
                "vllm", "paged continuous batching; ~2x serving throughput vs llama.cpp on CUDA (upstream benches)",
                "upstream", gain=2.0, gain_scope="batched CUDA serving throughput vs llama.cpp",
            ),
            RankedEngine("sglang", "Tier-1 CUDA adapter", "tier1"),
            RankedEngine(
                "tqllm", "TurboQuant C++ path for Qwen4/Inkling/Gemma/Nemotron-H",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
    },
    "amd-vulkan": {
        "rdna4": (
            RankedEngine(
                "plasm",
                "bare-metal gfx1201 kernels over /dev/kfd; upstream reports 462 tok/s EXL3-INT8 on R9700",
                "upstream",
            ),
            RankedEngine("llamacpp", "Vulkan fallback", "tier1"),
        ),
        "rdna3.5": (
            RankedEngine(
                "plasm",
                "Strix Halo gfx1151 kernels: QSA long-context, chunked prefill, WMMA GEMM over /dev/kfd",
                "upstream",
            ),
            RankedEngine("llamacpp", "Vulkan fallback", "tier1"),
        ),
        "*": (
            RankedEngine("llamacpp", "only verified engine on RDNA today (Vulkan backend)", "receipt"),
        ),
    },
    "intel-xe": {
        "*": (
            RankedEngine("llamacpp", "Vulkan candidate for Arc Xe; not measured here", "upstream"),
        ),
    },
    "cpu": {
        "*": (
            RankedEngine("llamacpp", "only CPU-verified path", "receipt"),
        ),
    },
}

# --------------------------------------------------------- classification ---

_APPLE_CHIP = re.compile(r"Apple\s+(M\d)(\s+(?:Pro|Max|Ultra))?", re.IGNORECASE)
_NVIDIA_CLASSES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"(RTX\s*50\d|GB10|GB200|B[12]00|sm_12|Blackwell)", "blackwell"),
        (r"(RTX\s*40\d|L40|Ada|sm_89)", "ada"),
        (r"(H[12]00|H800|sm_90|Hopper)", "hopper"),
        (r"(RTX\s*30\d|A10|A40|A100|A800|sm_8[06]|Ampere)", "ampere"),
    )
)
_AMD_CLASSES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"(RX\s*9\d{3}|gfx120|RDNA\s*4)", "rdna4"),
        (r"(Strix\s*Halo|gfx115|RDNA\s*3\.5)", "rdna3.5"),
        (r"(RX\s*7\d{3}|gfx110|RDNA\s*3)", "rdna3"),
    )
)
_INTEL_CLASSES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"(Arc\s*B\d|Battlemage|Xe2)", "xe2"),
        (r"(Arc\s*A\d|Alchemist|Xe)", "xe"),
    )
)

# Model id substring -> family class used by the matrix + tqllm support table.
_MODEL_FAMILIES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"deepseek[-_]?v?4\.1|deepseek[-_]?v?41", "deepseek_v41"),
        (r"muse[-_ ]?glimmer", "muse_glimmer"),
        (r"nemo[-_ ]?chonk", "nemochonk"),
        (r"mistral[-_ ]?5(?!\d)", "mistral5"),
        (r"nemotron[-_ ]?(?:labs[-_ ]?)?cascade[-_ ]?3(?!\d)", "nemotron_cascade3"),
        (r"nemotron[-_]?h", "nemotron-h"),
        (r"inkling", "inkling"),
        (r"gemma", "gemma"),
        (r"qwen4[-_]?(exp|moe)|qwen[-_]?4.*a\d+b", "qwen4exp"),  # Qwen4-35B-A3B is the MoE
        (r"qwen[-_]?4", "qwen4"),
        (r"qwen[-_]?3\.8", "qwen38"),
        (r"qwen[-_]?3\.5|qwen35", "qwen35"),
        (r"qwen[-_]?3[-_.]?next", "qwen3-next"),
        (r"qwen[-_]?3.*(moe|a\d+b)", "moe"),
        (r"qwen[-_]?3", "qwen3"),
        (r"moe|mixtral|a\d+b[-_]", "moe"),
    )
)


def classify_model(model_id: str) -> str:
    for pat, cls in _MODEL_FAMILIES:
        if pat.search(model_id):
            return cls
    return "*"


def _label(vendor: str, name: str) -> str:
    """'NVIDIA GeForce RTX 3090', not 'NVIDIA NVIDIA GeForce RTX 3090': probes report the vendor inside the name."""
    return name if name.lower().startswith(vendor.lower()) else f"{vendor} {name}"


def classify_host(inv: HostInventory) -> HwClass:
    """Collapse the probe's accelerator list into one serving class.

    Discrete accelerators outrank the SoC — an RTX host with integrated
    graphics is served by its NVIDIA class, not by 'cpu'."""
    accels = list(inv.accelerators)
    nvidias = [a for a in accels if a.vendor == "nvidia"]
    if nvidias:
        top = nvidias[0]
        gen = next((cls for pat, cls in _NVIDIA_CLASSES if pat.search(top.name)), "nvidia")
        return HwClass("nvidia-cuda", f"{_label('NVIDIA', top.name)} ({gen})", gen=gen)
    amds = [a for a in accels if a.vendor == "amd" and a.kind == "gpu"]
    if amds:
        gen = next((cls for pat, cls in _AMD_CLASSES if pat.search(amds[0].name)), "amd")
        return HwClass("amd-vulkan", f"{_label('AMD', amds[0].name)} ({gen})", gen=gen)
    intels = [a for a in accels if a.vendor == "intel" and a.kind == "gpu"]
    if intels:
        gen = next((cls for pat, cls in _INTEL_CLASSES if pat.search(intels[0].name)), "intel")
        return HwClass("intel-xe", f"{_label('Intel', intels[0].name)} ({gen})")
    apples = [a for a in accels if a.vendor == "apple"]
    if apples or (inv.os == "darwin" and inv.machine == "arm64"):
        chip = ""
        match = _APPLE_CHIP.search(inv.cpu_model or "")
        if match:
            chip = f"Apple {match[0].removeprefix('Apple ').strip()}"
        ane = any(a.kind == "npu" and "Neural Engine" in a.name for a in accels)
        cls = "apple-silicon" if inv.os == "darwin" else "apple-silicon-linux"
        return HwClass(cls, chip or "Apple Silicon",
                       "ANE present" if ane else "no ANE detected")
    return HwClass("cpu", inv.cpu_model or platform.machine() or "generic CPU")


# ------------------------------------------------------------- recommend ----

def _supports(info: EngineInfo, model_family: str) -> bool:
    return "*" in info.model_families or model_family in info.model_families


def recommendations(
    host: HostInventory,
    present_families: Sequence[str],
    model_family: str = "*",
    model_path: str | Path | None = None,
) -> list[Recommendation]:
    """Ranked install candidates: engines absent from `present_families`
    that can load the target model and rank above the best one installed.

    When `model_path` resolves to a recognizable weight format, engines
    that natively run that format lead the list — the generic matrix only
    fills in behind them, so a PTQ1_0 ternary pack surfaces the PrismML
    fork, a Strata checkpoint surfaces Strata, an MLX pack surfaces the
    Metal plugins, GGUF surfaces llama.cpp and safetensors vLLM/SGLang.
    """
    hw = classify_host(host)
    rows = _MATRIX.get(hw.cls, _MATRIX["cpu"])
    ranked = rows.get(model_family) or rows.get("*", ())
    if hw.gen and isinstance(rows.get(hw.gen), tuple):
        # gpu-generation rows (e.g. blackwell) outrank the class's generic row
        gen_ranked = rows.get(hw.gen)
        if not any(r.family in {f.lower() for f in present_families} for r in gen_ranked[:1]):
            ranked = gen_ranked
    present = {f.lower() for f in present_families}

    # The weight format names its native engines first — the match is the
    # file on disk, not the model id. A format the generic engines cannot
    # decode drops them entirely.
    fmt = detect_weight_format(model_path)
    # A format fit only counts where its engine runs — the matrix is
    # per-hw-class for the same reason; without this gate an HF
    # safetensors dir on Apple Silicon would surface vLLM/SGLang (CUDA
    # only) and an MLX pack on a CUDA host would surface oMLX (Metal only).
    fits = tuple(f for f in _FORMAT_RANK.get(fmt.fmt, ())
                 if f.hw is None or hw.cls in f.hw)
    fmt_ranked = [
        RankedEngine(f.family, f"{f.reason} [{fmt.note}]", f.evidence)
        for f in fits
    ]
    fmt_families = {f.family for f in fits}
    if fmt.fmt != "unknown" and fits:
        # Non-native engines cannot load the file; keep only the natives.
        merged = fmt_ranked + [r for r in ranked if r.family in fmt_families
                               and r.family not in {f.family for f in fmt_ranked}]
        ranked = tuple(merged)
    else:
        # unknown format — or a recognized one no engine on this hardware
        # class can serve: the per-class matrix is the honest fallback.
        ranked = tuple(fmt_ranked) + tuple(ranked)

    best_present = next((i for i, r in enumerate(ranked) if r.family in present), len(ranked))
    out: list[Recommendation] = []
    for i, r in enumerate(ranked):
        if r.family in present or i >= max(best_present, 1):
            # already installed, or ranked no better than what is running
            continue
        info = ENGINE_CATALOG.get(r.family)
        if info is None or not _supports(info, model_family):
            continue
        out.append(
            Recommendation(
                engine=r.family,
                title=info.title,
                model_family=model_family,
                reason=r.reason,
                evidence=r.evidence,
                gain=r.gain,
                gain_scope=r.gain_scope,
                installable=info.install is not None and info.install.kind != "manual",
                install_command=f"splice engines install {r.family}",
            )
        )
    return out


def hint_line(recs: Sequence[Recommendation]) -> str | None:
    """The single startup/doctor line — only for a quantified, material
    gain. Use one sentence, the number, the exact next command."""
    for rec in recs:
        if rec.gain is not None and rec.gain >= MATERIAL_GAIN:
            scope = f" on {rec.gain_scope}" if rec.gain_scope else ""
            return (
                f"splice: {rec.title} — {rec.evidence}-reported ~{rec.gain:g}x "
                f"faster{scope} — {rec.install_command}"
            )
    return None


# ---------------------------------------------------------------- install ---

def health_probe(port: int, *, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=timeout_s) as resp:
            return resp.status == 200
    except (OSError, urllib.error.URLError, ValueError):
        return False


def wait_healthy(port: int, wait_s: float, *, probe: Callable[[int], bool] = health_probe,
                 sleep: Callable[[float], None] = time.sleep) -> bool:
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if probe(port):
            return True
        sleep(1.0)
    return probe(port)


def plan_install(family: str) -> dict[str, Any] | None:
    info = ENGINE_CATALOG.get(family)
    if info is None or info.install is None:
        return None
    spec = info.install
    return {
        "engine": family,
        "title": info.title,
        "kind": spec.kind,
        "commands": [list(c) for c in spec.commands],
        "manual_steps": list(spec.manual_steps),
        "launch": spec.launch,
        "verify_port": spec.verify_port,
        "notes": spec.notes,
    }


def run_install(
    family: str,
    *,
    auto: bool,
    dry_run: bool,
    run: Callable[[Sequence[str], float], None] | None = None,
    confirm: Callable[[str], bool] | None = None,
    err=sys.stderr,
) -> tuple[dict[str, Any] | None, int]:
    """Execute an engine's InstallSpec. Never silent: a TTY answers one
    confirm prompt, a non-TTY caller needs --auto-install, --dry-run
    always just prints. Returns (plan, exit_code); plan is None when the
    engine has no install spec at all."""
    spec_plan = plan_install(family)
    if spec_plan is None:
        print(f"splice engines install: unknown engine or no install spec for {family!r}",
              file=err)
        return None, 2
    spec = ENGINE_CATALOG[family].install
    assert spec is not None
    if dry_run:
        spec_plan["dry_run"] = True
        return spec_plan, 0
    if spec.kind == "manual" or not spec.commands:
        steps = spec.manual_steps or ("see upstream docs: " + ENGINE_CATALOG[family].upstream,)
        spec_plan["manual"] = True
        print(f"splice: {spec_plan['title']} has no automated installer — upstream steps:",
              file=err)
        for i, step in enumerate(steps, 1):
            print(f"  {i}. {step}", file=err)
        return spec_plan, 2
    if not auto:
        question = (f"install {spec_plan['title']} via "
                    f"{' + '.join(c[0] for c in spec.commands)}?")
        if confirm is None:
            if not sys.stdin.isatty():
                print("splice engines install: refusing without --auto-install "
                      "(non-interactive)", file=err)
                return spec_plan, 2
            def confirm(q):
                return input(f"{q} [y/N] ").strip().lower() in ("y", "yes")
        if not confirm(question):
            print("splice engines install: declined", file=err)
            return spec_plan, 1
    runner = run or _default_runner
    try:
        for argv in spec.commands:
            runner(argv, INSTALL_TIMEOUT_S)
    except FileNotFoundError:
        print(f"splice engines install: {spec.commands[0][0]!r} not found — "
              f"install the tool first, then re-run "
              f"`splice engines install {family}`", file=err)
        return spec_plan, 3
    except subprocess.TimeoutExpired:
        print(f"splice engines install: {spec.commands[0][0]!r} timed out "
              f"after {INSTALL_TIMEOUT_S:.0f}s — retry or check the network",
              file=err)
        return spec_plan, 4
    return spec_plan, 0


def _default_runner(argv: Sequence[str], timeout_s: float) -> None:
    proc = subprocess.run(
        list(argv), capture_output=True, text=True, timeout=timeout_s, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(argv)} exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
