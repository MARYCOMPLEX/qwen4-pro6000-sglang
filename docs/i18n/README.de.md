<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 auf RTX PRO 6000 96GB (SGLang)

**Fokussiertes Ein-Klick-Modell-Deployment-Kit: reines BF16 ohne Quantisierung (`382+ tok/s`, `746K–823K` Kontext), inkrementeller Tool-Call-Streaming-Patch, optionale lokale OpenAI/Anthropic-Schicht und 12 gelöste Blackwell-`sm_120`-Fallstricke.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#inferenz--und-deployment-leistung)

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

</div>

---

## 🌟 Projektfokus

Dieses Repository konzentriert sich rein auf **das schnelle, reproduzierbare Modell-Deployment von `Qwen4-35B-A3B` Full BF16 + `DFlash2` mit SGLang auf einer RTX PRO 6000 96GB (`sm_120`)** — ohne eine bestimmte Netzwerk- oder Tunnel-Architektur vorzuschreiben. Starten Sie lokal `:8000` oder direkt SGLang `:8099` (`ENABLE_PROXY=0`).

## 📊 Inferenz- und Deployment-Leistung

| Metrik | SGLang-Standard | Empfohlen (`0.935`) | Max-Kontext (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Gewichte / KV / Mamba Präzision** | BF16 | **100 % Reines BF16 (ohne Quant.)** | **100 % Reines BF16 (ohne Quant.)** |
| **Reiner BF16-KV-Pool** | `361.920` Tokens | **`745.536` Tokens (~746K)** | **`822.720` Tokens (~823K)** |
| **Freier VRAM-Puffer** | ~3,0 GB | **`5,06 GB` (0 Triton-Warnungen)** | `3,18 GB` |
| **Spitzen-Decode (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Langkontext-Decode (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Radix-Cache-Trefferrate** | `0 %` | **`97,1 % – 99,9 %`** | `97,1 % – 99,9 %` |
| **Tool-Call-Streaming (50 Zeilen)** | `1` Chunk / `1.585 ms` Freeze | **`230–243` Chunks / `60 ms`** (OAI)<br>**`138` Chunks / `29 ms`** (Anthropic) | Gleich |
| **Deployment- & Startzeiten** | — | **Kalt-Deployment ~12–15 Min.** (DL ~6 Min. + 1. JIT ~5–8 Min.)<br>**Warm-Neustart ~2,5 Min.** | Gleich |

## 🚀 Schnellstart

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# Nur reines SGLang (:8099): ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# Nur inkrementeller Tool-Call-Patch: python patches/patch_qwen4_detector.py
```

## 🧩 12 gelöste Blackwell- & SGLang-Fallstricke

Details in **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** (CUDA 13.0 Pinning, `tilelang`/`flashinfer`/`numpy<2.5`-Matrix, Rust-Radix-ABI, initialer `sm_120`-JIT, Mamba `361K→746K–823K`, DFlash2-CLI-Flags, 5× `400`-Sanitizing, Entfernung von `x-anthropic-billing-header`, inkrementeller Tool-Call-Patch, Deaktivierung des `/health`-Prefills, Triton-MoE-VRAM-Reserve und Widerlegung der `slow tokenizer`-Warnung mit `6,39M tok/s`).

## 🔌 Beispiele & Lizenz

Siehe [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) und [`examples/sdk_examples.py`](../../examples/sdk_examples.py). Upstream: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv). **[Apache License 2.0](../../LICENSE)** (keine Modellgewichte; siehe **[`NOTICE`](../../NOTICE)** & **[`CITATION.cff`](../../CITATION.cff)**).
