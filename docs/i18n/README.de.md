<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 auf RTX PRO 6000 96GB (SGLang)

**Ein-Klick-Produktions-Deployment-Kit, inkrementeller Tool-Call-Streaming-Patch, dualer OpenAI/Anthropic-ASGI-Proxy und 12 praxiserprobte Blackwell-`sm_120`-Postmortems — für `382+ tok/s` und `746K–823K` reinen BF16-Kontext ohne Quantisierung.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#benchmarks-und-live-messungen)

<p align="center">
  <b>🌍 Sprachen:</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.fr.md">Français</a> ·
  <b>Deutsch</b> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.ar.md">العربية</a> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

[Schnellstart](#ein-klick-schnellstart) ·
[Benchmarks](#benchmarks-und-live-messungen) ·
[12 gelöste Fallstricke](#12-gelöste-blackwell--sglang-fallstricke) ·
[Client-Setup](#client-integration) ·
[Referenzen & IP](#referenzen-zitate--geistiges-eigentum)

</div>

---

## 🌟 Warum dieses Projekt existiert

Der Betrieb von **100 % Full BF16 `Qwen4-35B-A3B`** ([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) oder offizielles Checkpoint) kombiniert mit **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** Speculative Decoding auf einer einzelnen **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** liefert **`382+ tok/s`** und **`746K–823K` Tokens** rein in BF16.

Ein Standard-Deployment scheitert jedoch an 12 undokumentierten Stolpersteinen: CUDA-13.2-Konflikt mit Driver 580, `tilelang`/`flashinfer`/`numpy 2.5`-Kollisionen, Rust-Radix-ABI-Abstürzen, `361K`-Kontextlimit, Endlos-Kompaktierungsschleifen in Coding-Agents (5 `400`-Fehler + `x-anthropic-billing-header`), **1,6–14 s** Tool-Call-Streaming-Hängern und versteckten GPU-Prefills in `/health`. Dieses Apache-2.0-Kit löst alle Probleme reproduzierbar.

## ✨ Hauptfunktionen

- **Quantisierungsfreier BF16-Stack**: Gewichte, KV-Cache, Mamba-Zustände und DFlash2 komplett in BF16, mit Pinned-RAM-PLE-Offload.
- **Echtes inkrementelles Tool-Call-Streaming ([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))**: Ersetzt das vollständige `<tool_call>`-Puffern in `qwen4_detector.py` und verkürzt `1.585 ms` Stillstand auf **`29–60 ms` Chunks** (bitgenau identisches JSON).
- **V3.2 Dual-Protokoll-ASGI-Proxy ([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))**: OpenAI/Anthropic-Dual-Auth, automatische Bereinigung aller 5 `400`-Fehler, Entfernung von `x-anthropic-billing-header` (**97 %–99,9 % Radix-Cache-Treffer**), 15-s-SSE-Keepalive (gegen Cloudflare 524), transparente `gzip`-Request-Dekomprimierung und sofortiger Upstream-Abbruch bei Client-Disconnect.
- **Rein passiver Crash-Watchdog ([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** und **8-stufige E2E-Abnahmesuite ([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**.

## 📊 Benchmarks und Live-Messungen

| Metrik | SGLang-Standard | Dieses Kit (`0.935`, empfohlen) | Max-Kontext (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Gewichte / KV / Mamba Präzision** | BF16 | **100 % Reines BF16 (ohne Quant.)** | **100 % Reines BF16 (ohne Quant.)** |
| **Reiner BF16-KV-Pool** | `361.920` Tokens | **`745.536` Tokens (~746K)** | **`822.720` Tokens (~823K)** |
| **Spitzen-Decode (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Radix-Cache-Treffer (Claude Code)** | `0 %` | **`97,1 % – 99,9 %`** | `97,1 % – 99,9 %` |
| **Tool-Call-Streaming (50 Zeilen)** | `1` Chunk / `1.585 ms` Freeze | **`230–243` Chunks / `60 ms`** (OAI)<br>**`138` Chunks / `29 ms`** (Anthropic) | Gleich |
| **250 KB Upload TTFT (Interkontinental)** | `4.722 ms` | **`3.064 ms` kalt / `1.647 ms` Cache** (GZIP) | Gleich |

## 🚀 Ein-Klick-Schnellstart

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

Nur den inkrementellen Tool-Call-Patch auf ein bestehendes SGLang anwenden:
```bash
python patches/patch_qwen4_detector.py          # Patch anwenden + 20 Selbsttests
python patches/patch_qwen4_detector.py --revert # .orig-Backup wiederherstellen
```

## 🧩 12 gelöste Blackwell- & SGLang-Fallstricke

Vollständige Logs und Ursachenanalysen stehen in **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**:
1. **CUDA 13.2 bricht Driver 580** → explizites Pinning auf `cu130` & `torch==2.14.1+cu130`.
2. **`tilelang` / `flashinfer` / `numpy 2.5`-Konflikt** → verifizierte Paketmatrix.
3. **Rust-ABI-Absturz `TreeCoreInitParamsBinding`** → `.so`-Backup + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`.
4. **Erster `sm_120`-JIT-Timeout** → 900-s-Fenster & `--load-format dummy`-Vorkompilierung.
5. **Kontext auf `361K` begrenzt** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K`**.
6. **`--speculative-dflash-draft-kv-ring`-CLI-Fehler** → validierte DFlash2-Flags.
7. **Endlos-Kompaktierung (5 `400`-Fehler)** → V3.2-Proxy-Sanitizing & Auto-Retry.
8. **`0 %` Cache-Treffer in Claude Code** → automatische Entfernung von `x-anthropic-billing-header`.
9. **Tool-Call-Freeze von `1,6–14 s`** → inkrementeller Patch (`29–60 ms`).
10. **Versteckter 30-s-GPU-Prefill in `/health`** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` + `/v1/models`-Check.
11. **31× Triton-MoE-VRAM-Warnungen** → Standard `0.935` (`5,06 GB` Reserve) + `--chunked-prefill-size 16384`.
12. **Cloudflare IPv6 `SSLEOFError` & Upload-Latenz** → GZIP-Decode, `no-transform`-Header & IPv4-Routing.

## 🔌 Client-Integration

Siehe [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh), [`examples/sdk_examples.py`](../../examples/sdk_examples.py), [`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) und [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml).

## 📚 Referenzen, Zitate & Geistiges Eigentum

- Upstream-Quellen: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv).
- Lizenz & IP: Sämtlicher eigener Code und alle Dokumente stehen unter **[Apache License 2.0](../../LICENSE)**. Dieses Repository **hostet und verteilt keine Modellgewichte**. Vollständige Marken- und Drittanbieterhinweise finden sich in **[`NOTICE`](../../NOTICE)** und **[`CITATION.cff`](../../CITATION.cff)**.
