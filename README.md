<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 on RTX PRO 6000 96GB (SGLang)

**One-click production deployment kit, incremental tool-call streaming patch, dual OpenAI/Anthropic ASGI proxy, and 12 battle-tested Blackwell `sm_120` engineering postmortems — hitting `382+ tok/s` and `746K–823K` pure BF16 context with zero quantization.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](docs/TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#benchmarks--live-measurements)
[![Tool Streaming](https://img.shields.io/badge/Tool_Streaming-29–60ms_Incremental-00C7B7)](patches/patch_qwen4_detector.py)

<p align="center">
  <b>🌍 Languages:</b>
  <b>English</b> ·
  <a href="docs/i18n/README.zh-CN.md">简体中文</a> ·
  <a href="docs/i18n/README.zh-TW.md">繁體中文</a> ·
  <a href="docs/i18n/README.ja.md">日本語</a> ·
  <a href="docs/i18n/README.ko.md">한국어</a> ·
  <a href="docs/i18n/README.es.md">Español</a> ·
  <a href="docs/i18n/README.fr.md">Français</a> ·
  <a href="docs/i18n/README.de.md">Deutsch</a> ·
  <a href="docs/i18n/README.ru.md">Русский</a> ·
  <a href="docs/i18n/README.pt-BR.md">Português</a> ·
  <a href="docs/i18n/README.ar.md">العربية</a> ·
  <a href="docs/i18n/README.hi.md">हिन्दी</a>
</p>

[Quick Start](#-one-click-quick-start) ·
[Architecture](#-system-architecture) ·
[Benchmarks](#-benchmarks--live-measurements) ·
[12 Pitfalls Solved](#-12-real-world-blackwell--sglang-pitfalls-solved) ·
[Client Setup](#-client-integration-claude-code--openai--anthropic) ·
[References & IP](#-references-citations--intellectual-property)

</div>

---

## 🌟 Why This Project Exists

Running **100% Full BF16 `Qwen4-35B-A3B`** (official or community abliterated [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)) alongside **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative decoding on a single **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** unlocks extraordinary speed (`382+ tok/s`) and massive pure-BF16 context (`746K–823K` tokens).

**In practice, deploying it raw hits a minefield of undocumented failures:**
- `cuda-toolkit 13.2` silently breaks Driver 580 (`CUDA 13.0`) hosts;
- `tilelang` and `flashinfer-python` fight over `apache-tvm-ffi` & `numpy 2.5`;
- Overlaying Qwen4's SGLang commit triggers Rust `TreeCoreInitParamsBinding` ABI crashes;
- Default Mamba cache sizing caps context at `361K` instead of `746K–823K`;
- Coding agents (Claude Code, Cline, Roo, OpenCode) get trapped in **infinite compaction loops** due to 5 strict `encoding_qwen4.py` `400 Bad Request` rejections + volatile `x-anthropic-billing-header` cache busting;
- Upstream `qwen4_detector.py` **freezes tool-call streaming for 1.6s–14s** until `</tool_call>` closes;
- SGLang's `/health` silently runs a **1-token GPU prefill + `sleep(1)`** every 30 seconds!

**This repository turns all of those hard-won lessons into a single reproducible, tested, Apache-2.0 deployment kit.**

---

## ✨ Key Features

- **Zero-Quantization Full BF16 Stack**: 100% BF16 model weights + BF16 KV cache + BF16 Mamba SSM states + BF16 DFlash2 draft KV, using pinned host RAM Per-Layer Embedding offload (`--ple-offload-embedding --ple-offload-backend pinned` + `SGLANG_ENABLE_QWEN4_PLE_FUSION=1`).
- **True Incremental Tool-Call Streaming (`patches/patch_qwen4_detector.py`)**: Replaces upstream whole-block `<tool_call>` buffering with a schema-aware streaming state machine — emitting function names instantly and streaming string parameters (`content`, `code`, `command`, `patch`) token-by-token (`1,585ms` freeze → **`29–60ms` chunks**, 100% bit-for-bit identical JSON).
- **V3.2 Pure-ASGI Dual-Protocol Proxy (`proxy/qwen4_proxy_v3.py`)**:
  - Dual auth (`Authorization: Bearer` & `x-api-key`) for **OpenAI** (`/v1/chat/completions`, `/v1/responses`) and **Anthropic** (`/v1/messages`).
  - Automatically sanitizes all **5 Qwen4 SGLang `400` triggers** (`reasoning_effort`, top-level `thinking`, conflicting `enable_thinking`, non-JSON tool history, and `max_tokens` context overflow with transparent auto-clamp retry).
  - Strips volatile Claude Code `x-anthropic-billing-header` system blocks → **97%–99.9% Radix + Mamba prefix cache hit**.
  - Emits 15s SSE `: keepalive\n\n` frames + `Cache-Control: no-cache, no-transform` (anti-Cloudflare 524) and transparently decompresses `Content-Encoding: gzip` request payloads.
  - Immediate client-disconnect upstream socket abort (zero zombie GPU jobs) + rolling last-request keep-alive replay endpoints.
- **Strictly Passive Crash-Only Watchdog (`watchdog/service_watchdog_qwen4.py`)**: Probes `/v1/models` every 30s (zero GPU overhead, zero synthetic load) and auto-recovers crashed processes.
- **8-Check Automated Acceptance Suite (`scripts/verify_qwen4_e2e.py`)**: Verifies auth, streaming TPS, incremental tool-call chunking, Anthropic billing-header Radix caching, all 5 `400` sanitizations, gzip uploads, and non-refusal quality.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    C["AI Coding Agents & SDKs\n(Claude Code / OpenAI / Anthropic / CLIProxyAPI)"]
    CF["Cloudflare Tunnel (HTTP/2)\nQuick / Named / Direct"]
    P["V3.2 Pure-ASGI Proxy (:8000)\n• Dual Auth & GZIP Decode\n• Billing-Header Strip & 5x 400 Sanitizer\n• 15s SSE Keepalive & Abort Guard"]
    S["SGLang Engine (:8099)\n• Full BF16 Qwen4-35B-A3B + Pinned PLE\n• DFlash2 Speculative Decoding (block=8)\n• Patched Incremental qwen4_detector.py\n• 746K–823K Pure BF16 KV + Mamba Radix"]
    W["Passive Watchdog (30s)\n• Probes /v1/models (Zero GPU)\n• Auto-restart on crash only"]

    C -- "HTTPS + SSE / GZIP" --> CF
    CF --> P
    P -- "HTTP/1.1 Loopback" --> S
    W -. "Passive Health Check" .-> P
    W -. "Passive Health Check" .-> S
```

---

## 📊 Benchmarks & Live Measurements

Measured on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM, `sm_120`, PCIe Gen5 x16, Driver `580.82.07`, CUDA `13.0`, 176 GiB Host RAM)** serving `yanauto/Qwen4-35B-A3B-Heretic` (BF16) + `RadixArk/Qwen4-35B-A3B-Dflash2` (BF16):

| Metric | Default SGLang Setup | This Kit (`--mem-fraction-static 0.935`) | Max-Context Mode (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Weight / KV / Mamba Precision** | BF16 | **100% Pure BF16 (Zero Quant)** | **100% Pure BF16 (Zero Quant)** |
| **Pure BF16 KV Context Pool** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **Free GPU Headroom (Post-Init)** | ~3.0 GB | **`5.06 GB` (Recommended)** | `3.18 GB` |
| **Peak Decode Speed (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Long-Context Decode (90K–166K)** | — | **`130–265 tok/s`** (`accept len 2.0–3.5`) | `120–265 tok/s` |
| **Cold Prefill (41K–55K Tokens)** | ~2.0 s | **`1.5–2.0 s`** (~24K–35K tok/s) | `1.5–2.0 s` |
| **Radix Prefix Cache Hit (Claude Code)** | `0%` (busted by billing header) | **`97.1% – 99.9%`** (up to 166K+ ctx) | `97.1% – 99.9%` |
| **Tool-Call Streaming (50-line file)** | `1` chunk / **`1,585ms` freeze** | **`230–243` chunks / `60ms` max gap** (OAI)<br>**`138` chunks / `29ms` max gap** (Anthropic) | Same |
| **250 KB Cross-Continent Upload TTFT** | `4,722 ms` (raw JSON) | **`3,064 ms` cold / `1,647 ms` cached** (GZIP) | Same |
| **Tokenizer Speed (82.6K Tokens)** | `13.0 ms` (`6.39M tok/s`) | `13.0 ms` (`6.39M tok/s`) | `13.0 ms` |

---

## 🚀 One-Click Quick Start

### Prerequisites
- **GPU**: NVIDIA RTX PRO 6000 96GB (Blackwell `sm_120`) — or any ≥96 GB CUDA 13.0+ Linux GPU (e.g. H200 / B200 / bare-metal / Docker / Colab G4).
- **Host RAM**: ≥ 64 GiB free (for pinned Per-Layer Embedding offload; 128+ GiB recommended).
- **Disk**: ≥ 110 GB free for BF16 weights + DFlash2 draft model + JIT caches.
- **OS / Driver**: Ubuntu 22.04/24.04 (Linux x86_64), NVIDIA Driver ≥ 580 (CUDA 13.0+).

### 1. Zero-Config Deployment (Auto API Key + Cloudflare Quick Tunnel)

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

> **Timing note**: Parallel HF Xet download (~6 min) + isolated `uv` `.venv` setup + first-run Blackwell `sm_120` JIT compilation (~5–8 min; subsequent restarts take ~2.5 min). When complete, the script runs all **8 E2E acceptance checks** and prints `DEPLOY_SUCCESS!` along with your `public_url` and `api_key` (saved to `$WORK_DIR/qwen4_endpoint.json`).

### 2. Optional Deployment Modes

<details>
<summary><b>Permanent Domain (Cloudflare Named Tunnel)</b></summary>

```bash
CF_TUNNEL_MODE=named \
CF_TUNNEL_TOKEN="<YOUR_CLOUDFLARE_TUNNEL_TOKEN>" \
PERMANENT_URL="https://qwen4.yourdomain.com" \
API_KEY="sk-qwen4-your-strong-secret" \
bash scripts/deploy_qwen4_pro6000.sh
```

</details>

<details>
<summary><b>Direct LAN / Reverse Proxy (No Tunnel)</b></summary>

```bash
CF_TUNNEL_MODE=none PROXY_HOST=0.0.0.0 PROXY_PORT=8000 \
bash scripts/deploy_qwen4_pro6000.sh
```

</details>

<details>
<summary><b>Switch Model Checkpoint (e.g., Official Qwen4 or Max 823K Context)</b></summary>

```bash
# Use any compatible Qwen4-35B-A3B Hugging Face repo & push pure-BF16 context to 823K:
MODEL_REPO="yanauto/Qwen4-35B-A3B-Heretic" \
MEM_FRACTION_STATIC=0.955 \
bash scripts/deploy_qwen4_pro6000.sh
```

</details>

### 3. Apply Only the Incremental Tool-Call Streaming Patch (Existing SGLang Users)

Already running SGLang with Qwen4 and tired of 2–14s tool-call freezes?

```bash
python patches/patch_qwen4_detector.py            # Applies patch + runs 20-case equivalence self-test
python patches/patch_qwen4_detector.py --revert   # Restores .orig backup cleanly anytime
```

---

## 🧩 12 Real-World Blackwell & SGLang Pitfalls Solved

Every single issue below was encountered and resolved on live RTX PRO 6000 hardware. Read the full logs, stack traces, and root-cause analysis in **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](docs/TROUBLESHOOTING_AND_PITFALLS.md)**.

| # | Pitfall Encountered | Root Cause | Solution Baked Into This Kit |
| :-: | :--- | :--- | :--- |
| **1** | CUDA 13.2 breaks Driver 580 | PyPI pulls `cuda-toolkit 13.2` / `cu132` | Explicit `--extra-index-url .../cu130` pinning `torch==2.14.1+cu130` |
| **2** | `tilelang` vs `tvm-ffi` / `numpy 2.5` clash | Conflicting version bounds across wheels | Verified lock: `flashinfer-python==0.7.6.post1`, `tilelang==0.1.16`, `apache-tvm-ffi==0.1.12`, `numpy<2.5` |
| **3** | Rust `TreeCoreInitParamsBinding` crash | `.so` ABI mismatch after Qwen4 commit overlay | Backup/restore `.so` + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python` |
| **4** | First-run `sm_120` JIT timeout (`cub_topk.cu`) | Blackwell CUBIN compilation takes 5–10 min | 900s warmup window + optional `RUN_DRYRUN_WARMUP=1` (`--load-format dummy`) |
| **5** | Context stuck at `361K` on 96 GB GPU | Default Mamba slots & prefill CUDA graphs eat VRAM | `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K` BF16** |
| **6** | `--speculative-dflash-draft-kv-ring` error | Internal `ServerArgs` field, not a CLI flag | Verified DFlash2 flag set (`--speculative-dflash-block-size 8 --speculative-use-block-verification`) |
| **7** | Infinite agent compaction loop (`400` errors) | 5 strict `encoding_qwen4.py` validation traps | V3.2 proxy auto-sanitizes `reasoning_effort`, `thinking`, tool JSON, & clamps `max_tokens` |
| **8** | `0%` prefix cache hit in Claude Code | Volatile `x-anthropic-billing-header` in `system` | V3.2 proxy strips billing header → **`97%–99.9%` Radix cache hit** |
| **9** | Tool-call streaming freezes `1.6s–14s` | Upstream `qwen4_detector.py` buffers full `<tool_call>` | `patches/patch_qwen4_detector.py` → **`29–60ms` real-time chunks** |
| **10** | Hidden 30s GPU dummy prefill + log spam | SGLang `/health` runs `/health_generate` (1 tok + `sleep(1)`) | `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` + probe `/v1/models` |
| **11** | 31× Triton `fused_moe_kernel` low-VRAM warns | `0.955` leaves only `0.73 GiB` free device mem | Default `--mem-fraction-static 0.935` (`5.06 GB` headroom) + `--chunked-prefill-size 16384` |
| **12** | Cloudflare IPv6 `SSLEOFError` & 250KB upload lag | Broken dual-stack IPv6 TLS resets + uncompressed JSON | V3.2 `gzip` request decode + `Cache-Control: no-cache, no-transform` + IPv4 routing guidance |

---

## 🔌 Client Integration (Claude Code / OpenAI / Anthropic)

### Claude Code (`examples/claude_code_env.sh`)
```bash
export ANTHROPIC_BASE_URL="https://YOUR_ENDPOINT_DOMAIN"
export ANTHROPIC_AUTH_TOKEN="sk-qwen4-YOUR_API_KEY"
export ANTHROPIC_MODEL="qwen4-35b-a3b-heretic"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="670000"
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="90"
export API_TIMEOUT_MS="600000"
claude
```

### OpenAI / Anthropic Python SDKs & Gateways
- See [`examples/sdk_examples.py`](examples/sdk_examples.py) for streaming OpenAI + Anthropic SDK calls.
- See [`examples/cc_switch_provider.json`](examples/cc_switch_provider.json) for CC-Switch import.
- See [`examples/cliproxyapi_vllm_snippet.yaml`](examples/cliproxyapi_vllm_snippet.yaml) for CLIProxyAPI (includes IPv4 proxy tip to bypass dual-stack IPv6 TLS resets).

### Verified Package Matrix (`sm_120` / Driver 580 / CUDA 13.0)

| Component | Verified Version / Pin |
| :--- | :--- |
| Python / OS | Python `3.12.3` / Ubuntu Linux x86_64 |
| NVIDIA Driver / CUDA | `580.82.07` / CUDA `13.0` (`sm_120`) |
| PyTorch / Triton | `torch==2.14.1+cu130` / `triton==3.8.0` |
| SGLang | Commit [`29781401fcfbd1d9969837e852219f8bdf19f82a`](https://github.com/sgl-project/sglang/commit/29781401fcfbd1d9969837e852219f8bdf19f82a) + `sglang-kernel==0.4.11` |
| Attention & Compilers | `flashinfer-python==0.7.6.post1` · `tilelang==0.1.16` · `apache-tvm-ffi==0.1.12` · `quack-kernels==0.6.5` |
| Tokenization & Grammar | `transformers==5.19.0` · `tiktoken==0.14.0` · `xgrammar==0.2.7` · `numpy==2.4.6` |
| Transport & Proxy | `httpx==0.29.0` · `uvicorn==0.56.0` · `hf-xet==1.8.2` · `cloudflared` |

---

## 🧪 Running Offline Tests & Live Verification

```bash
# Offline unit tests (runs on Windows/macOS/Linux without GPU)
python -m unittest discover -s tests -v

# Live 8-check E2E acceptance suite against a running server
python scripts/verify_qwen4_e2e.py --url https://YOUR_ENDPOINT_DOMAIN --key sk-qwen4-YOUR_API_KEY
```

---

## 📚 References, Citations & Intellectual Property

### Upstream Models, Engines & Documentation
- **Qwen Model Family**: [QwenLM on GitHub](https://github.com/QwenLM) · [Qwen Official Blog](https://qwenlm.github.io/)
- **BF16 Community Uncensored Checkpoint**: [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)
- **DFlash2 Speculative Draft Model**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **SGLang Serving Engine & RadixAttention**: [sgl-project/sglang](https://github.com/sgl-project/sglang) · Zheng et al., *"SGLang: Efficient Execution of Structured Language Model Programs"* ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104))
- **FlashInfer**: [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) · Ye et al., *"FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving"* ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005))
- **XGrammar**: [mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar) · Dong et al., *"XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models"* ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100))
- **Cloudflare Tunnel**: [Cloudflare Zero Trust Tunnel Docs](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/)
- **uv Package Manager**: [astral-sh/uv](https://github.com/astral-sh/uv)
- **API Specifications**: [OpenAI API Reference](https://platform.openai.com/docs/api-reference) · [Anthropic Messages API](https://docs.anthropic.com/en/api/messages)

### Citing This Repository
GitHub natively reads [`CITATION.cff`](CITATION.cff), or use BibTeX:

```bibtex
@software{qwen4_pro6000_sglang_2026,
  author  = {MARYCOMPLEX},
  title   = {qwen4-pro6000-sglang: Full BF16 Qwen4-35B-A3B + DFlash2 Production Deployment Kit for RTX PRO 6000 96GB},
  year    = {2026},
  url     = {https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang},
  license = {Apache-2.0}
}
```

### License, Trademarks & Intellectual Property Notice
- **Code & Docs License**: All original scripts, proxy middleware, streaming patches, tests, and documentation in this repository are licensed under the **[Apache License 2.0](LICENSE)** (with explicit patent grant).
- **Model Weights**: This repository **does not host or redistribute any model weights**. Weights are fetched directly from Hugging Face at runtime and remain governed by their respective upstream licenses.
- **Third-Party Attribution & Trademarks**: See **[`NOTICE`](NOTICE)** for complete attribution to Alibaba Cloud / Qwen Team, `yanauto`, `RadixArk`, SGLang, FlashInfer, PyTorch, NVIDIA, Anthropic, OpenAI, and Cloudflare. This is an independent community engineering project and is not affiliated with or endorsed by any trademark holder.

---

<div align="center">
  If this repository saved you hours of Blackwell `sm_120` & SGLang debugging, please consider leaving a ⭐ Star!
</div>
