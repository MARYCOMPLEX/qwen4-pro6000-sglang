<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 em RTX PRO 6000 96GB (SGLang)

**Kit focado na implantação do modelo em um clique: BF16 puro sem quantização (`382+ tok/s`, `746K–823K` contexto), patch de streaming incremental de tool-calls, camada local opcional OpenAI/Anthropic e 12 armadilhas reais em Blackwell `sm_120` resolvidas.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#desempenho-de-inferência-e-implantação)

<p align="center">
  <b>🌍 Idiomas:</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.ru.md">Русский</a> ·
  <b>Português</b> ·
  <a href="README.ar.md">العربية</a> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

</div>

---

## 🌟 Foco do projeto

Este repositório foca estritamente em **implantar e otimizar `Qwen4-35B-A3B` Full BF16 + `DFlash2` no SGLang em RTX PRO 6000 96GB (`sm_120`)**, sem impor túneis ou gateways externos. Suba localmente na porta `:8000` ou SGLang puro em `:8099` (`ENABLE_PROXY=0`) e integre à sua própria rede.

## 📊 Desempenho de inferência e implantação

| Métrica | SGLang padrão | Recomendado (`0.935`) | Contexto máx. (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Precisão Pesos / KV / Mamba** | BF16 | **100% BF16 puro (sem quant.)** | **100% BF16 puro (sem quant.)** |
| **Pool KV BF16 puro** | `361.920` tokens | **`745.536` tokens (~746K)** | **`822.720` tokens (~823K)** |
| **Folga livre de VRAM** | ~3,0 GB | **`5,06 GB` (0 avisos Triton)** | `3,18 GB` |
| **Velocidade de pico (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Contexto longo (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Acerto de cache Radix** | `0%` | **`97,1% – 99,9%`** | `97,1% – 99,9%` |
| **Tool-call streaming (50 linhas)** | `1` chunk / `1.585 ms` pausa | **`230–243` chunks / `60 ms`** (OAI)<br>**`138` chunks / `29 ms`** (Anthropic) | Igual |
| **Tempo de implantação** | — | **Implantação fria ~12–15 min** (download ~6 min + 1º JIT ~5–8 min)<br>**Reinicio quente ~2,5 min** | Igual |

## 🚀 Início rápido

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# Somente SGLang direto (:8099): ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# Somente patch incremental de tool-calls: python patches/patch_qwen4_detector.py
```

## 🧩 12 armadilhas reais de Blackwell & SGLang resolvidas

Detalhes completos em **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** (CUDA 13.0, matriz `tilelang`/`flashinfer`/`numpy<2.5`, Rust Radix ABI, primeiro JIT `sm_120`, Mamba `361K→746K–823K`, flags DFlash2, saneamento 5× `400`, remoção de `x-anthropic-billing-header`, patch streaming tool-calls, desativar prefill em `/health`, folga VRAM Triton MoE e desmistificação do aviso `slow tokenizer` a `6,39M tok/s`).

## 🔌 Exemplos e licença

Veja [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) e [`examples/sdk_examples.py`](../../examples/sdk_examples.py). Projetos upstream: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv). **[Apache License 2.0](../../LICENSE)** (sem pesos de modelos; ver **[`NOTICE`](../../NOTICE)** e **[`CITATION.cff`](../../CITATION.cff)**).
