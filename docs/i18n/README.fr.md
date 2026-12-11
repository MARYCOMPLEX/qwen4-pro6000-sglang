<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 sur RTX PRO 6000 96 Go (SGLang)

**Kit focalisé sur le déploiement du modèle en un clic : BF16 pur sans quantification (`382+ tok/s`, `746K–823K` contexte), correctif de streaming incrémental d'appels d'outils, couche locale optionnelle OpenAI/Anthropic et 12 pièges Blackwell `sm_120` résolus.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#performances-dinférence-et-de-déploiement)

<p align="center">
  <b>🌍 Langues :</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.es.md">Español</a> ·
  <b>Français</b> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.ar.md">العربية</a> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

</div>

---

## 🌟 Objectif du projet

Ce dépôt se concentre strictement sur **le déploiement et l'optimisation de `Qwen4-35B-A3B` Full BF16 + `DFlash2` sous SGLang sur RTX PRO 6000 96 Go (`sm_120`)**, sans imposer de tunnel ou de passerelle réseau externe. Lancez la couche locale (`:8000`) ou SGLang pur (`:8099`, `ENABLE_PROXY=0`) et exposez-le selon votre propre infrastructure.

## 📊 Performances d'inférence et de déploiement

| Métrique | SGLang par défaut | Recommandé (`0.935`) | Contexte max (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Précision Poids / KV / Mamba** | BF16 | **100 % BF16 pur (zéro quant.)** | **100 % BF16 pur (zéro quant.)** |
| **Pool KV BF16 pur** | `361 920` tokens | **`745 536` tokens (~746K)** | **`822 720` tokens (~823K)** |
| **Marge VRAM libre** | ~3,0 Go | **`5,06 Go` (0 alerte Triton)** | `3,18 Go` |
| **Débit pic (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Long contexte (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Taux de cache Radix** | `0 %` | **`97,1 % – 99,9 %`** | `97,1 % – 99,9 %` |
| **Tool-call streaming (50 lignes)** | `1` chunk / `1 585 ms` gel | **`230–243` chunks / `60 ms`** (OAI)<br>**`138` chunks / `29 ms`** (Anthropic) | Identique |
| **Temps de déploiement** | — | **Déploiement froid ~12–15 min** (DL ~6 min + 1er JIT ~5–8 min)<br>**Redémarrage chaud ~2,5 min** | Identique |

## 🚀 Démarrage rapide

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# SGLang seul (:8099) : ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# Correctif streaming tool-calls seul : python patches/patch_qwen4_detector.py
```

## 🧩 12 pièges Blackwell & SGLang résolus

Post-mortem complet dans **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** (CUDA 13.0, matrice `tilelang`/`flashinfer`/`numpy<2.5`, ABI Rust Radix, JIT `sm_120`, Mamba `361K→746K–823K`, options DFlash2, assainissement 5× `400`, suppression de `x-anthropic-billing-header`, streaming incrémental tool-calls, désactivation du prefill `/health`, marge Triton MoE et faux avertissement `slow tokenizer` mesuré à `6,39M tok/s`).

## 🔌 Exemples & Licence

Voir [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) et [`examples/sdk_examples.py`](../../examples/sdk_examples.py). Projets amont : [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv). Licence **[Apache License 2.0](../../LICENSE)** (sans poids de modèles ; voir **[`NOTICE`](../../NOTICE)** et **[`CITATION.cff`](../../CITATION.cff)**).
