# Battle-Tested Engineering Postmortem: 12 Real-World Pitfalls Deploying Full BF16 Qwen4-35B-A3B + DFlash2 on RTX PRO 6000 96GB (Blackwell `sm_120`)

> Every single pitfall below was hit on a live **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`, Driver 580.82.07, CUDA 13.0, Python 3.12.3)** serving **100% Full BF16 `Qwen4-35B-A3B-Heretic` + `DFlash2`** via **SGLang**, and verified with exact logs, root causes, and production fixes.

---

## Table of Contents
1. [CUDA 13.2 vs Driver 580 (CUDA 13.0) Dependency Drift](#1-cuda-132-vs-driver-580-cuda-130-dependency-drift)
2. [`tilelang` vs `apache-tvm-ffi` & `numpy>=2.5` Resolution Conflict](#2-tilelang-vs-apache-tvm-ffi--numpy25-resolution-conflict)
3. [SGLang Qwen4 Commit Overlay & Rust Extension ABI Mismatch (`TreeCoreInitParamsBinding`)](#3-sglang-qwen4-commit-overlay--rust-extension-abi-mismatch-treecoreinitparamsbinding)
4. [Blackwell `sm_120a`/`sm_120f` First-Run JIT Compilation Timeout (`cub_topk.cu`)](#4-blackwell-sm_120asm_120f-first-run-jit-compilation-timeout-cub_topkcu)
5. [Default Context Stuck at ~361K Instead of ~746K–823K Pure BF16](#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
6. [Non-Existent CLI Flag `--speculative-dflash-draft-kv-ring`](#6-non-existent-cli-flag---speculative-dflash-draft-kv-ring)
7. [Infinite Agent Compaction Loop: 5 Hidden SGLang Qwen4 `400 Bad Request` Triggers](#7-infinite-agent-compaction-loop-5-hidden-sglang-qwen4-400-bad-request-triggers)
8. [Claude Code `x-anthropic-billing-header` Destroying Radix Prefix Cache](#8-claude-code-x-anthropic-billing-header-destroying-radix-prefix-cache)
9. [Tool-Call Streaming Freeze (`1.6s–14s` Dead Silence in Upstream `qwen4_detector.py`)](#9-tool-call-streaming-freeze-16s14s-dead-silence-in-upstream-qwen4_detectorpy)
10. [Hidden 30-Second GPU Dummy Prefill Trap (`GET /health` == `/health_generate`)](#10-hidden-30-second-gpu-dummy-prefill-trap-get-health--health_generate)
11. [Triton `fused_moe_kernel` Low-VRAM Device-Load Warnings at `0.955` Static Fraction](#11-triton-fused_moe_kernel-low-vram-device-load-warnings-at-0955-static-fraction)
12. [Dual-Stack Cloudflare IPv6 `SSLEOFError`, 250KB Upload Latency & the "Slow Tokenizer" Red Herring](#12-dual-stack-cloudflare-ipv6-ssleoferror-250kb-upload-latency--the-slow-tokenizer-red-herring)

---

## 1. CUDA 13.2 vs Driver 580 (CUDA 13.0) Dependency Drift

- **Symptom**: Upgrading `flashinfer-python` or `sglang` pulls `cuda-toolkit==13.2.2` / `nvidia-cublas==13.4` / `torch+cu132`, causing CUDA driver mismatch or runtime linker errors on Linux/Colab hosts running NVIDIA Driver `580.82.07` (CUDA 13.0 ceiling).
- **Root Cause**: PyPI default indexes resolve newer CUDA 13.2 wheels unless pinned explicitly against `https://download.pytorch.org/whl/cu130`.
- **Verified Fix** (baked into [`scripts/deploy_qwen4_pro6000.sh`](../scripts/deploy_qwen4_pro6000.sh)):
  ```bash
  uv pip install --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    "torch==2.14.1+cu130" "flashinfer-python==0.7.6.post1" \
    "tilelang==0.1.16" "apache-tvm-ffi==0.1.12" "numpy<2.5"
  ```
- **Verified SGLang Assertions**: Engine startup explicitly checks `flashinfer_python >= 0.7.6.post1` and `sglang-kernel >= 0.4.11`.

---

## 2. `tilelang` vs `apache-tvm-ffi` & `numpy>=2.5` Resolution Conflict

- **Symptom**: `ImportError` or dependency solver conflict between older `tilelang` (`apache-tvm-ffi<=0.1.11,>=0.1.10`) and `flashinfer-python==0.7.6.post1` (`apache-tvm-ffi<0.2,>=0.1.12`), or ABI breakage with `numpy 2.5+`.
- **Fix**: Pin `tilelang==0.1.16`, `apache-tvm-ffi==0.1.12`, and `numpy<2.5` (resolves cleanly to `numpy==2.4.6`).

---

## 3. SGLang Qwen4 Commit Overlay & Rust Extension ABI Mismatch (`TreeCoreInitParamsBinding`)

- **Symptom**:
  1. Installing latest SGLang `git+https://...` from source fails or takes 20+ minutes without Rust toolchain (`cargo`).
  2. Skipping Rust rebuild via `SGLANG_BUILD_RUST_EXTS=none` while reusing prebuilt `.so` files from base `sglang` causes `TreeCoreInitParamsBinding` ABI mismatch on startup when initializing the Rust Unified Radix Tree Core.
- **Root Cause**: The Python layer at commit `29781401fcfbd1d9969837e852219f8bdf19f82a` passes updated struct fields to the compiled Rust `mem_cache.cpython-312-x86_64-linux-gnu.so`.
- **Verified Fix**:
  1. Install base `sglang[all]` first, back up `sglang/srt/rust_extensions/*.so`, overlay the Qwen4 Python commit with `SGLANG_BUILD_RUST_EXTS=none --no-deps --force-reinstall`, and restore `.so` files.
  2. Switch the Radix Tree Core backend to pure Python (zero measurable overhead at `max_running_requests=3`):
     ```bash
     export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
     ```

---

## 4. Blackwell `sm_120a`/`sm_120f` First-Run JIT Compilation Timeout (`cub_topk.cu`)

- **Symptom**: First engine startup hangs for 5–10 minutes during FlashInfer / SGLang kernel compilation (`cub_topk.cu`, `grouped_gemma_rmsnorm.cuh`, `fused_moe_kernel`), getting killed by short 180s–360s orchestration timeouts.
- **Root Cause**: Blackwell (`sm_120`) kernels compile PTX/CUBIN on first run into `/root/.cache/sglang` and `/root/.triton/cache`.
- **Verified Fix**:
  - Allow up to **900s** on the very first run (or run with `RUN_DRYRUN_WARMUP=1` using `--load-format dummy`, which skips loading 70 GB of weights while compiling and permanently caching every Blackwell kernel!).
  - Once cached, subsequent full BF16 restarts take only **~2.5 minutes**.
  - Enable Per-Layer Embedding fusion + pinned host RAM offload so full BF16 weights + DFlash2 + huge BF16 KV fit in 96 GB VRAM:
    ```bash
    export SGLANG_ENABLE_QWEN4_PLE_FUSION=1
    # CLI flags:
    --ple-offload-embedding --ple-offload-backend pinned
    ```

---

## 5. Default Context Stuck at ~361K Instead of ~746K–823K Pure BF16

- **Symptom**: Even on a 96 GB RTX PRO 6000, default SGLang sizing allocates only ~`361,920` KV tokens because default `--max-mamba-cache-size` reserves gigabytes of unused Mamba SSM state slots and prefill CUDA graphs eat gigabytes of activation buffers.
- **Verified Fix** (zero quantization — 100% BF16 weights + BF16 KV + BF16 Mamba SSM + BF16 DFlash2 draft KV):
  ```bash
  --dtype bfloat16 \
  --kv-cache-dtype bf16 \
  --mamba-ssm-dtype bfloat16 \
  --max-mamba-cache-size 16 \
  --max-running-requests 3 \
  --disable-prefill-cuda-graph \
  --cuda-graph-backend-decode full \
  --cuda-graph-max-bs-decode 3 \
  --mem-fraction-static 0.935 \
  --chunked-prefill-size 16384
  ```
- **Measured Results on RTX PRO 6000 96GB**:
  - `--mem-fraction-static 0.935` (Recommended default): **`745,536` pure BF16 tokens (~746K)**, `5.06 GB` free GPU headroom, **`382+ tok/s`** peak decode.
  - `--mem-fraction-static 0.955` (Max pure BF16 context): **`822,720` pure BF16 tokens (~823K)**, `3.18 GB` headroom, **`300–373 tok/s`** decode.

---

## 6. Non-Existent CLI Flag `--speculative-dflash-draft-kv-ring`

- **Symptom**: Passing `--speculative-dflash-draft-kv-ring` crashes `sglang.launch_server` with `unrecognized arguments`.
- **Root Cause**: `speculative_dflash_draft_kv_ring` is an internal derived field in `ServerArgs`, NOT a user CLI flag (and on `flashinfer` draft attention backend, SGLang logs `DFLASH draft KV ring: off, draft backend 'flashinfer' has no window index path`).
- **Verified Fix**: Use the verified DFlash2 flag set:
  ```bash
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification
  ```

---

## 7. Infinite Agent Compaction Loop: 5 Hidden SGLang Qwen4 `400 Bad Request` Triggers

- **Symptom**: Coding agents (Claude Code, Cline, Roo Code, OpenCode) suddenly fail at ~40K tokens or loop endlessly trying to auto-compact context.
- **Root Cause**: Qwen4's chat encoder (`encoding_qwen4.py`) enforces strict validation and throws `400 Bad Request` on 5 common client payloads:
  1. `reasoning_effort="medium"` or `"none"` or `"minimal"` → Qwen4 ONLY accepts `("xhigh", "high", "low", "off")`.
  2. **Subtle SGLang bug**: Sending top-level `reasoning_effort="off"` gets internally remapped by SGLang to `"none"`, which `encoding_qwen4.py` then rejects with `400 unsupported reasoning_effort value: 'none'`!
  3. Sending `chat_template_kwargs.enable_thinking=False` together with any `reasoning_effort` triggers a conflict `400`.
  4. Sending top-level `thinking` (e.g., `{"type": "disabled"}`) on `/v1/chat/completions` logs `Ignoring unsupported apply_chat_template arguments: thinking` on every turn and silently leaves thinking enabled!
  5. Historical `tool_calls[].function.arguments` containing raw non-JSON strings fail `strict_arguments=True` with `400`.
  6. `input_tokens + max_tokens > max_req_len` returns `400` instead of clamping `max_tokens`.
- **Verified Fix** (automated in [`proxy/qwen4_proxy_v3.py`](../proxy/qwen4_proxy_v3.py) V3.2):
  - Maps `medium` → `high`; translates `off`/`none`/`minimal`/`disabled` by **removing `reasoning_effort`** and setting `chat_template_kwargs.enable_thinking = False`.
  - Translates top-level `thinking` on `/v1/chat/completions` → `chat_template_kwargs.enable_thinking` and removes top-level `thinking` (while preserving native `thinking` on Anthropic `/v1/messages`).
  - Repairs non-JSON `tool_calls[].function.arguments` into valid JSON objects (`{"_raw": ...}` / `{"value": ...}`).
  - Detects context-length overflow `400` responses, clamps `max_tokens = max_len - input_tokens - 64`, and transparently retries once.

---

## 8. Claude Code `x-anthropic-billing-header` Destroying Radix Prefix Cache

- **Symptom**: Every Claude Code turn recomputes the entire 50K–150K prompt from scratch (`0%` cache hit).
- **Root Cause**: Claude Code prepends a volatile `x-anthropic-billing-header: cc_version=...; cch=<random_hash>;` text block at index 0 of `system`, invalidating the Radix + Mamba prefix tree from token 0 on every turn.
- **Verified Fix** (automated in [`proxy/qwen4_proxy_v3.py`](../proxy/qwen4_proxy_v3.py)): Automatically strips any `system` block containing `x-anthropic-billing-header` on `/v1/messages`, immediately restoring **97%–99.9% Radix + Mamba prefix cache hit** (verified live up to `166K+` context).

---

## 9. Tool-Call Streaming Freeze (`1.6s–14s` Dead Silence in Upstream `qwen4_detector.py`)

- **Symptom**: Normal text & `<think>` stream smoothly at `12–39ms/chunk`, yet whenever the model calls a tool (`write_file`, `edit_file`, `bash`), the UI freezes completely for **1.6s to 14s** with zero bytes arriving, then dumps the entire tool call in a single giant chunk right before `[DONE]`.
- **Root Cause**: Upstream `sglang/srt/function_call/qwen4_detector.py` (`_CallScanner`) explicitly states:
  > *"the text of a block is collected in pieces until its closing lines arrive."*
  Every byte between `<tool_call>` and `</function>\n</tool_call>` is buffered in RAM until the closing tag arrives.
- **Verified Fix** ([`patches/patch_qwen4_detector.py`](../patches/patch_qwen4_detector.py)):
  - Emits `ToolCallItem(name=func_name, parameters="{")` the instant `<tool_call>\n<function=NAME>\n` arrives.
  - For pure `"type": "string"` parameters (covering `content`, `code`, `command`, `patch`, `path`, etc.), streams characters live via exact algebraic JSON string escaping (`json.dumps(chunk, ensure_ascii=False)[1:-1]`), holding back only a single `\n` at line boundaries to disambiguate `</parameter>`.
  - **Live Before/After Measurement** (50-line `write_file` tool call over Cloudflare):
    - **Before**: `tool = 1` chunk, **`max_chunk_gap = 1,585ms`**
    - **After (OpenAI `/v1/chat/completions`)**: **`tool = 230–243` chunks**, **`max_chunk_gap = 60ms`** (**26× improvement**), 100% valid JSON
    - **After (Anthropic `/v1/messages`)**: **`tool = 138` chunks**, **`max_chunk_gap = 29ms`**, 100% valid JSON

---

## 10. Hidden 30-Second GPU Dummy Prefill Trap (`GET /health` == `/health_generate`)

- **Symptom**: `sglang.log` spams `Prefill batch, #new-seq: 1, #new-token: 1, #cached-token: 0` every 30 seconds, each taking 1 full second.
- **Root Cause**: In SGLang `http_server.py`, `@app.get("/health")` shares the handler with `@app.get("/health_generate")`, which submits a 1-token dummy generation request (`input_ids=[0]`) and executes `await asyncio.sleep(1)` whenever `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` is enabled (the default).
- **Verified Fix**:
  1. Set `export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` in `start_sglang.sh`.
  2. Point both `qwen4_proxy_v3.py` `/health` and `service_watchdog_qwen4.py` to `GET http://127.0.0.1:8099/v1/models` (1ms, zero GPU work, zero log spam).

---

## 11. Triton `fused_moe_kernel` Low-VRAM Device-Load Warnings at `0.955` Static Fraction

- **Symptom**: At `--mem-fraction-static 0.955`, free device memory drops to `0.73 GiB`, emitting `Triton kernel 'fused_moe_kernel' device-loaded after serving started (free device mem: 0.73 GiB)` across 17/25 turns on new `#new-token` bucket lengths.
- **Verified Fix**: Lower default `--mem-fraction-static` from `0.955` to **`0.935`** (increases free GPU budget from `3.18 GB` to **`5.06 GB`** while still providing **`745,536` pure BF16 tokens**) and bump `--chunked-prefill-size` to **`16384`** (cuts chunk loop overhead in half).

---

## 12. Dual-Stack Cloudflare IPv6 `SSLEOFError`, 250KB Upload Latency & the "Slow Tokenizer" Red Herring

- **Myth busted**: SGLang logs `UserWarning: Using a slow tokenizer. This might cause a significant slowdown.` for `Qwen4Tokenizer`. **Benchmarking on live hardware disproved this**: `Qwen4Tokenizer` uses Rust `tiktoken` internally and encodes **`82,627` tokens (224 KB) in `13.0 ms`** (`6.39M tok/s`)!
- **Real network culprit**:
  1. On dual-stack ISPs/TUN setups, Cloudflare IPv6 (`2606:4700:...`) frequently resets TLS with `SSLEOFError: UNEXPECTED_EOF_WHILE_READING`, causing clients to stall, retry, or flap across 3 different egress IPs per minute. **Fix**: route your tunnel domain via a stable IPv4 proxy/rule.
  2. Uploading raw `250 KB` JSON prompts across continents adds `2–3s` before SGLang receives byte #1. **Fix**: V3.2 proxy transparently decompresses `Content-Encoding: gzip` request bodies (`247,708 B` → `952 B`, cutting cold 55K end-to-end TTFT from `4,722ms` to `3,064ms`, and cached TTFT to `1,647ms`) and sends `Cache-Control: no-cache, no-transform` + 15s SSE heartbeats to prevent Cloudflare 524 timeouts.
