#!/usr/bin/env bash
# Copyright 2026 qwen4-pro6000-sglang contributors
# Licensed under the Apache License, Version 2.0
#
# One-click production deployer for Full BF16 Qwen4-35B-A3B + DFlash2 on
# NVIDIA RTX PRO 6000 96GB (Blackwell sm_120) with SGLang, V3.2 Dual-Auth Proxy,
# Incremental Tool-Call Streaming Patch, Cloudflare Tunnel, and Passive Watchdog.
#
# Quick start (zero-config Quick Tunnel + random API key):
#   bash scripts/deploy_qwen4_pro6000.sh
#
# Optional named Cloudflare tunnel:
#   CF_TUNNEL_MODE=named CF_TUNNEL_TOKEN="<TOKEN>" PERMANENT_URL="https://llm.example.com" \
#   API_KEY="sk-qwen4-custom" bash scripts/deploy_qwen4_pro6000.sh
#
# Optional direct (no tunnel):
#   CF_TUNNEL_MODE=none PROXY_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

WORK_DIR="${WORK_DIR:-$([[ -d /content && -w /content ]] && echo /content/qwen4_deploy || echo "$HOME/qwen4_deploy")}"
MODEL_REPO="${MODEL_REPO:-yanauto/Qwen4-35B-A3B-Heretic}"
DRAFT_REPO="${DRAFT_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
SERVED_MODEL="${SERVED_MODEL:-qwen4-35b-a3b-heretic}"

# Verified SGLang Qwen4 commit + CUDA 13.0 / Blackwell sm_120 dependency pins
SGLANG_COMMIT="${SGLANG_COMMIT:-29781401fcfbd1d9969837e852219f8bdf19f82a}"
TORCH_VER="${TORCH_VER:-2.14.1}"
FLASHINFER_VER="${FLASHINFER_VER:-0.7.6.post1}"
TILELANG_VER="${TILELANG_VER:-0.1.16}"
TVM_FFI_VER="${TVM_FFI_VER:-0.1.12}"

# Tuning knobs (default = 746K pure BF16 + 5 GiB free headroom; set 0.955 for 823K pure BF16)
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.935}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-16}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-3}"
DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-8}"
RUN_DRYRUN_WARMUP="${RUN_DRYRUN_WARMUP:-0}"
APPLY_STREAM_TOOL_PATCH="${APPLY_STREAM_TOOL_PATCH:-1}"

# Networking / Auth / Tunnel
SGLANG_PORT="${SGLANG_PORT:-8099}"
PROXY_HOST="${PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-8000}"
CF_TUNNEL_MODE="${CF_TUNNEL_MODE:-quick}"   # quick | named | none
CF_TUNNEL_TOKEN="${CF_TUNNEL_TOKEN:-}"
PERMANENT_URL="${PERMANENT_URL:-}"
API_KEY="${API_KEY:-}"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

mkdir -p "$WORK_DIR"/{logs,models}
cd "$WORK_DIR"

log "=== 1/7 Hardware & Environment Preflight ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. A CUDA GPU is required." >&2
  exit 1
fi
GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader | head -n1)"
log "GPU: $GPU_INFO"
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
if [[ "$VRAM_MB" -lt 85000 ]]; then
  log "WARNING: Detected ${VRAM_MB} MiB VRAM (< 85 GiB). Full BF16 Qwen4-35B-A3B + DFlash2 targets 96 GB GPUs (RTX PRO 6000)."
fi
free -h | sed -n '1,2p'
df -h "$WORK_DIR" | sed -n '1,2p'

if [[ -z "$API_KEY" ]]; then
  API_KEY="sk-qwen4-$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
  log "Generated random API Key (saved to $WORK_DIR/qwen4_endpoint.json)."
fi

log "=== 2/7 Installing uv & cloudflared ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export PATH="$HOME/.local/bin:$PATH"

if [[ "$CF_TUNNEL_MODE" != "none" ]] && ! command -v cloudflared >/dev/null 2>&1; then
  log "Downloading cloudflared (linux-amd64)..."
  curl -fL --retry 3 "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

log "=== 3/7 Starting Background HF Xet Weight Download (BF16 + DFlash2) ==="
MODEL_DIR="$WORK_DIR/models/qwen4-35b-a3b-heretic-bf16"
DRAFT_DIR="$WORK_DIR/models/qwen4-35b-a3b-dflash2"

if [[ ! -d "$WORK_DIR/.dl_venv" ]]; then
  uv venv --python 3.12 "$WORK_DIR/.dl_venv"
  uv pip install --python "$WORK_DIR/.dl_venv/bin/python" "huggingface-hub>=1.0" hf-xet
fi

cat > "$WORK_DIR/download_weights.py" <<PY
import os, time
from huggingface_hub import snapshot_download

token = os.environ.get("HF_TOKEN") or None
for repo, dst in [("$DRAFT_REPO", "$DRAFT_DIR"), ("$MODEL_REPO", "$MODEL_DIR")]:
    t0 = time.time()
    print(f"[DL] Downloading {repo} -> {dst} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=dst, token=token, max_workers=8)
    print(f"[DL] Finished {repo} in {time.time()-t0:.1f}s", flush=True)
PY

"$WORK_DIR/.dl_venv/bin/python" -u "$WORK_DIR/download_weights.py" > "$WORK_DIR/logs/download.log" 2>&1 &
DL_PID=$!
log "Model download running in background (PID=$DL_PID, log=$WORK_DIR/logs/download.log)"

log "=== 4/7 Building Isolated Python 3.12 SGLang + Blackwell CUDA 13.0 .venv ==="
VENV="$WORK_DIR/.venv"
if [[ ! -d "$VENV" ]]; then
  uv venv --python 3.12 "$VENV"
fi
VPY="$VENV/bin/python"

# Step 4a: Base sglang release wheel provides prebuilt Rust extensions (.so)
uv pip install --python "$VPY" --index-strategy unsafe-best-match \
  "sglang[all]" "httpx>=0.28" "uvicorn>=0.34" "jsonschema>=4.23"

# Backup prebuilt Rust .so files before overlaying Qwen4-capable SGLang commit
SITE_PKG="$("$VPY" -c 'import site; print(site.getsitepackages()[0])')"
rm -rf /tmp/sglang_so_bak && mkdir -p /tmp/sglang_so_bak
if [[ -d "$SITE_PKG/sglang/srt/rust_extensions" ]]; then
  cp -a "$SITE_PKG/sglang/srt/rust_extensions" /tmp/sglang_so_bak/rust_extensions
fi

# Step 4b: Upgrade sglang python package to verified Qwen4 commit (skip Rust recompile)
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$VPY" --no-deps --force-reinstall \
  "sglang @ git+https://github.com/sgl-project/sglang.git@${SGLANG_COMMIT}#subdirectory=python"

# Restore prebuilt Rust .so extensions (Radix Tree Core uses Python backend to avoid ABI mismatch)
if [[ -d /tmp/sglang_so_bak/rust_extensions ]]; then
  mkdir -p "$SITE_PKG/sglang/srt/rust_extensions"
  cp -an /tmp/sglang_so_bak/rust_extensions/* "$SITE_PKG/sglang/srt/rust_extensions/" || true
fi

# Step 4c: Pin CUDA 13.0 + FlashInfer + TileLang + TVM-FFI + NumPy<2.5 to match Driver 580+ (Blackwell sm_120)
uv pip install --python "$VPY" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  "torch==${TORCH_VER}+cu130" \
  "flashinfer-python==${FLASHINFER_VER}" \
  "tilelang==${TILELANG_VER}" \
  "apache-tvm-ffi==${TVM_FFI_VER}" \
  "numpy<2.5"

# Verify critical imports before loading weights
"$VPY" -c '
import torch, flashinfer, tilelang, tvm_ffi, transformers, sglang
print("STACK_OK:", {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cap": torch.cuda.get_device_capability(0),
    "flashinfer": flashinfer.__version__,
    "tilelang": tilelang.__version__,
    "tvm_ffi": tvm_ffi.__version__,
    "transformers": transformers.__version__,
})
'

# Step 4d: Apply incremental tool-call streaming patch to qwen4_detector.py
if [[ "$APPLY_STREAM_TOOL_PATCH" == "1" ]]; then
  log "Applying incremental tool-call streaming patch to qwen4_detector.py..."
  "$VPY" "$REPO_ROOT/patches/patch_qwen4_detector.py"
fi

log "Waiting for background weight download (PID=$DL_PID) to complete..."
wait "$DL_PID"
log "Weights download complete!"

log "=== 5/7 Generating Runtime Launch Scripts ==="
cp -f "$REPO_ROOT/proxy/qwen4_proxy_v3.py" "$WORK_DIR/qwen4_proxy_v3.py"
cp -f "$REPO_ROOT/watchdog/service_watchdog_qwen4.py" "$WORK_DIR/service_watchdog_qwen4.py"

cat > "$WORK_DIR/start_sglang.sh" <<SH
#!/usr/bin/env bash
set -euo pipefail
WORK="$WORK_DIR"
export CUDA_HOME="\${CUDA_HOME:-/usr/local/cuda}"
export PATH="\$CUDA_HOME/bin:\$WORK/.venv/bin:\$PATH"
export LIBRARY_PATH="\$CUDA_HOME/lib64:\$CUDA_HOME/lib64/stubs:/usr/lib64-nvidia:\${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="\$CUDA_HOME/lib64:/usr/lib64-nvidia:\${LD_LIBRARY_PATH:-}"
export SGLANG_ENABLE_QWEN4_PLE_FUSION=1
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export CUDA_DEVICE_MAX_CONNECTIONS=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0

exec "\$WORK/.venv/bin/python" -m sglang.launch_server \\
  --model-path "$MODEL_DIR" \\
  --served-model-name "$SERVED_MODEL" \\
  --trust-remote-code \\
  --host 127.0.0.1 \\
  --port "$SGLANG_PORT" \\
  --tp 1 \\
  --dtype bfloat16 \\
  --kv-cache-dtype bf16 \\
  --mamba-ssm-dtype bfloat16 \\
  --ple-offload-embedding \\
  --ple-offload-backend pinned \\
  --linear-attn-prefill-backend flashinfer \\
  --linear-attn-decode-backend flashinfer \\
  --speculative-algorithm DFLASH \\
  --speculative-draft-model-path "$DRAFT_DIR" \\
  --speculative-dflash-block-size "$DFLASH_BLOCK_SIZE" \\
  --speculative-draft-kv-cache-dtype bf16 \\
  --speculative-use-block-verification \\
  --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" \\
  --max-running-requests "$MAX_RUNNING_REQUESTS" \\
  --disable-prefill-cuda-graph \\
  --cuda-graph-backend-decode full \\
  --cuda-graph-max-bs-decode "$MAX_RUNNING_REQUESTS" \\
  --mem-fraction-static "$MEM_FRACTION_STATIC" \\
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \\
  --reasoning-parser qwen4 \\
  --tool-call-parser qwen4
SH
chmod +x "$WORK_DIR/start_sglang.sh"

# Optional dummy dry-run to pre-warm Blackwell JIT caches in <5s weight load before real weights
if [[ "$RUN_DRYRUN_WARMUP" == "1" ]]; then
  log "Running optional --load-format dummy JIT warmup (up to 900s on first Blackwell run)..."
  timeout 900 bash -c "
    sed 's|--tool-call-parser qwen4|--tool-call-parser qwen4 --load-format dummy|' '$WORK_DIR/start_sglang.sh' > '$WORK_DIR/start_sglang_dryrun.sh'
    bash '$WORK_DIR/start_sglang_dryrun.sh' > '$WORK_DIR/logs/dryrun.log' 2>&1 &
    DR_PID=\$!
    for i in \$(seq 1 180); do
      if curl -sf http://127.0.0.1:${SGLANG_PORT}/v1/models >/dev/null 2>&1; then
        kill \$DR_PID 2>/dev/null || true
        wait \$DR_PID 2>/dev/null || true
        exit 0
      fi
      kill -0 \$DR_PID 2>/dev/null || exit 1
      sleep 5
    done
    kill -9 \$DR_PID 2>/dev/null || true
    exit 1
  " && log "Dummy JIT warmup succeeded!" || log "Dummy warmup exited non-zero; continuing to real startup."
fi

log "=== 6/7 Launching SGLang, V3.2 Proxy, Tunnel & Passive Watchdog ==="
pkill -f "[s]ervice_watchdog_qwen4.py" 2>/dev/null || true
pkill -f "[q]wen4_proxy_v3.py" 2>/dev/null || true
pkill -f "[s]glang.launch_server" 2>/dev/null || true
sleep 2

nohup bash "$WORK_DIR/start_sglang.sh" > "$WORK_DIR/logs/sglang.log" 2>&1 </dev/null &
SGL_PID=$!
log "SGLang started (PID=$SGL_PID). Waiting for :${SGLANG_PORT}/v1/models (first Blackwell JIT run may take 5-10 min; cached ~2.5 min)..."

READY=0
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${SGLANG_PORT}/v1/models" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$SGL_PID" 2>/dev/null; then
    echo "ERROR: SGLang exited unexpectedly! Last 40 lines of $WORK_DIR/logs/sglang.log:" >&2
    tail -n 40 "$WORK_DIR/logs/sglang.log" >&2
    exit 1
  fi
  sleep 5
done
if [[ "$READY" != "1" ]]; then
  echo "ERROR: Timed out waiting for SGLang on :${SGLANG_PORT}." >&2
  tail -n 40 "$WORK_DIR/logs/sglang.log" >&2
  exit 1
fi

MAX_CTX="$(grep -oE 'max_total_num_tokens=[0-9]+' "$WORK_DIR/logs/sglang.log" 2>/dev/null | tail -n1 | cut -d= -f2 || true)"
MAX_CTX="${MAX_CTX:-745536}"
log "SGLang READY! Detected pure BF16 max_total_num_tokens=${MAX_CTX}"

cat > "$WORK_DIR/start_proxy.sh" <<SH
#!/usr/bin/env bash
set -uo pipefail
WORK="$WORK_DIR"
export QWEN4_UPSTREAM_URL="http://127.0.0.1:${SGLANG_PORT}"
export QWEN4_API_KEY="${API_KEY}"
export QWEN4_MODEL_NAME="${SERVED_MODEL}"
export QWEN4_PROXY_HOST="${PROXY_HOST}"
export QWEN4_PROXY_PORT="${PROXY_PORT}"
export QWEN4_SSE_KEEPALIVE_SEC="15.0"
export QWEN4_MAX_CTX_TOKENS="${MAX_CTX}"
export QWEN4_ERR_LOG_PATH="\$WORK/logs/proxy_errors.log"
exec "\$WORK/.venv/bin/python" -u "\$WORK/qwen4_proxy_v3.py"
SH
chmod +x "$WORK_DIR/start_proxy.sh"

nohup bash "$WORK_DIR/start_proxy.sh" > "$WORK_DIR/logs/proxy.log" 2>&1 </dev/null &
sleep 2
curl -sf "http://127.0.0.1:${PROXY_PORT}/health" | tee /dev/stderr
echo ""

PUBLIC_URL="http://${PROXY_HOST}:${PROXY_PORT}"
if [[ "$CF_TUNNEL_MODE" == "named" ]]; then
  if [[ -z "$CF_TUNNEL_TOKEN" ]]; then
    echo "ERROR: CF_TUNNEL_MODE=named requires CF_TUNNEL_TOKEN." >&2
    exit 1
  fi
  printf '%s' "$CF_TUNNEL_TOKEN" > "$WORK_DIR/.cf_tunnel_token"
  chmod 600 "$WORK_DIR/.cf_tunnel_token"
  cat > "$WORK_DIR/start_tunnel.sh" <<SH
#!/usr/bin/env bash
set -uo pipefail
TOKEN=\$(cat "$WORK_DIR/.cf_tunnel_token")
exec cloudflared tunnel --no-autoupdate run --protocol http2 --token "\$TOKEN"
SH
  chmod +x "$WORK_DIR/start_tunnel.sh"
  pkill -f "[c]loudflared tunnel" 2>/dev/null || true
  nohup bash "$WORK_DIR/start_tunnel.sh" > "$WORK_DIR/logs/cloudflared.log" 2>&1 </dev/null &
  sleep 4
  PUBLIC_URL="${PERMANENT_URL:-https://YOUR_NAMED_TUNNEL_DOMAIN}"
elif [[ "$CF_TUNNEL_MODE" == "quick" ]]; then
  cat > "$WORK_DIR/start_tunnel.sh" <<SH
#!/usr/bin/env bash
set -uo pipefail
exec cloudflared tunnel --no-autoupdate --protocol http2 --url "http://127.0.0.1:${PROXY_PORT}"
SH
  chmod +x "$WORK_DIR/start_tunnel.sh"
  pkill -f "[c]loudflared tunnel" 2>/dev/null || true
  nohup bash "$WORK_DIR/start_tunnel.sh" > "$WORK_DIR/logs/cloudflared.log" 2>&1 </dev/null &
  for i in $(seq 1 20); do
    QURL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$WORK_DIR/logs/cloudflared.log" | head -n1 || true)"
    if [[ -n "$QURL" ]]; then
      PUBLIC_URL="$QURL"
      break
    fi
    sleep 1
  done
fi

# Start passive crash-only watchdog
QWEN4_WORK_DIR="$WORK_DIR" CF_TUNNEL_MODE="$CF_TUNNEL_MODE" \
  nohup "$VPY" -u "$WORK_DIR/service_watchdog_qwen4.py" >> "$WORK_DIR/logs/watchdog.log" 2>&1 </dev/null &

cat > "$WORK_DIR/qwen4_endpoint.json" <<JSON
{
  "public_url": "${PUBLIC_URL}",
  "local_url": "http://127.0.0.1:${PROXY_PORT}",
  "api_key": "${API_KEY}",
  "model": "${SERVED_MODEL}",
  "max_ctx_tokens": ${MAX_CTX},
  "tunnel_mode": "${CF_TUNNEL_MODE}"
}
JSON
chmod 600 "$WORK_DIR/qwen4_endpoint.json"

log "=== 7/7 Running 8-Check End-to-End Verification ==="
"$VPY" "$REPO_ROOT/scripts/verify_qwen4_e2e.py" --info "$WORK_DIR/qwen4_endpoint.json"

log "DEPLOY_SUCCESS!"
log "Public URL : ${PUBLIC_URL}"
log "Model      : ${SERVED_MODEL} (${MAX_CTX} pure BF16 tokens)"
log "Endpoint   : ${WORK_DIR}/qwen4_endpoint.json"
