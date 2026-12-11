<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 en RTX PRO 6000 96GB (SGLang)

**Kit centrado en el despliegue del modelo en producción: BF16 puro sin cuantización (`382+ tok/s`, `746K–823K` contexto), parche de streaming incremental de tool-calls, capa local opcional OpenAI/Anthropic y 12 problemas reales de Blackwell `sm_120` resueltos.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#rendimiento-de-inferencia-y-despliegue)

<p align="center">
  <b>🌍 Idiomas:</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <b>Español</b> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.ar.md">العربية</a> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

</div>

---

## 🌟 Enfoque del proyecto

Este repositorio se centra exclusivamente en **desplegar y exprimir `Qwen4-35B-A3B` Full BF16 + `DFlash2` en SGLang sobre una RTX PRO 6000 96GB (`sm_120`)**, sin imponerte ninguna arquitectura de red o túnel externo. Levanta `:8000` (capa compatible OpenAI/Anthropic) o SGLang directo `:8099` (`ENABLE_PROXY=0`) y conéctalo como prefieras.

## 📊 Rendimiento de inferencia y despliegue

| Métrica | SGLang por defecto | Recomendado (`0.935`) | Contexto máx. (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Precisión Pesos / KV / Mamba** | BF16 | **100% BF16 puro (sin cuant.)** | **100% BF16 puro (sin cuant.)** |
| **Pool KV BF16 puro** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **Margen VRAM libre** | ~3.0 GB | **`5.06 GB` (0 avisos Triton)** | `3.18 GB` |
| **Velocidad pico (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Contexto largo (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Acierto caché Radix** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **Tool-call streaming (50 líneas)** | `1` chunk / `1,585ms` pausa | **`230–243` chunks / `60ms`** (OAI)<br>**`138` chunks / `29ms`** (Anthropic) | Igual |
| **Tiempos de despliegue** | — | **Despliegue frío ~12–15 min** (descarga ~6 min + 1er JIT ~5–8 min)<br>**Reinicio en caliente ~2.5 min** | Igual |

## 🚀 Inicio rápido

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# Solo SGLang directo (:8099): ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# Solo parche incremental de tool-calls: python patches/patch_qwen4_detector.py
```

## 🧩 12 problemas reales de Blackwell & SGLang resueltos

Ver análisis completo en **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** (pinning CUDA 13.0, matriz `tilelang`/`flashinfer`/`numpy<2.5`, Rust Radix ABI, primer JIT `sm_120`, Mamba `361K→746K–823K`, flags DFlash2, saneamiento 5× `400`, eliminación de `x-anthropic-billing-header`, parche streaming tool-calls, desactivar prefill en `/health`, margen Triton MoE y desmentido del aviso `slow tokenizer` a `6.39M tok/s`).

## 🔌 Ejemplos y licencia

Ejemplos en [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) y [`examples/sdk_examples.py`](../../examples/sdk_examples.py). Proyectos upstream: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv). Licencia **[Apache License 2.0](../../LICENSE)** (sin pesos de modelos; ver **[`NOTICE`](../../NOTICE)** y **[`CITATION.cff`](../../CITATION.cff)**).
