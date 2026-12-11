<div align="center">

# ⚡ Qwen4-35B-A3B 滿血 BF16 + DFlash2 模型一鍵部署套件（RTX PRO 6000 96GB / SGLang）

**專注於單卡 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 的模型部署與極致效能調優：純 BF16 零量化、`382+ tok/s` 峰值解碼、`746K–823K` 純 BF16 上下文、工具呼叫增量串流補丁、可選本地 OpenAI/Anthropic 相容層，以及 12 項實戰踩坑復盤。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#實測推理與部署性能)

<p align="center">
  <b>🌍 語言切換：</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <b>繁體中文</b> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.ar.md">العربية</a> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

</div>

---

## 🌟 專案定位

本倉庫聚焦於 **單卡 RTX PRO 6000 96GB (`sm_120`) 滿血 BF16 `Qwen4-35B-A3B` + `DFlash2` 的模型部署本身**（不綁定任何特定外網隧道或個人閘道架構）：完整打包 CUDA 13.0 依賴矩陣、Rust ABI 保護、Mamba 上下文解放（`361K → 746K–823K`）、逐 Token 增量工具呼叫串流補丁（[`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py)）與可選本地 OpenAI/Anthropic 相容層（[`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py)，`ENABLE_PROXY=1|0`）。

## 📊 實測推理與部署性能

| 指標 | SGLang 預設 | 推薦配置 (`0.935`) | 極限上下文 (`0.955`) |
| :--- | :---: | :---: | :---: |
| **權重 / KV / Mamba 精度** | BF16 | **100% 純 BF16（零量化）** | **100% 純 BF16（零量化）** |
| **純 BF16 KV 上下文池** | `361,920` tokens | **`745,536` tokens（~746K）** | **`822,720` tokens（~823K）** |
| **初始化後顯存餘量** | ~3.0 GB | **`5.06 GB`（零 Triton 告警）** | `3.18 GB` |
| **峰值解碼速度（DFlash2）** | ~318 tok/s | **`382+ tok/s`**（`accept len = 5.53`） | `300–373 tok/s` |
| **長上下文解碼（90K–166K）** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Radix 前綴快取命中（Agent）** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **工具呼叫串流（50 行程式碼）** | `1` 分片 / `1,585ms` 假死 | **`230–243` 分片 / `60ms`** (OAI)<br>**`138` 分片 / `29ms`** (Anthropic) | 同左 |
| **部署與重啟耗時** | — | **冷部署 ~12–15 分鐘**（下載 ~6 分 + 首次 JIT ~5–8 分）<br>**熱重啟 ~2.5 分鐘** | 同左 |

## 🚀 一鍵快速部署

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# 若只需原生 SGLang (:8099)：ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# 僅對現有 SGLang 套用增量工具串流補丁：python patches/patch_qwen4_detector.py
```

## 🧩 12 項 Blackwell & SGLang 實戰踩坑

詳見 **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**：CUDA 13.0 鎖定、`tilelang`/`flashinfer`/`numpy<2.5` 黃金版本、Rust Radix ABI、首次 `sm_120` JIT、`361K→746K–823K` Mamba 調優、DFlash2 CLI 參數、5 類 `400` 清洗、計費標頭剝離、工具串流增量補丁、`/health` 關閉隱藏 GPU 推論、Triton MoE 顯存餘量，以及 `Using a slow tokenizer` 誤報實測（`6.39M tok/s`）。

## 🔌 用戶端範例與授權

範例見 [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) 與 [`examples/sdk_examples.py`](../../examples/sdk_examples.py)。上游專案：[QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv)。採用 **[Apache License 2.0](../../LICENSE)** 授權（不含模型權重，詳見 **[`NOTICE`](../../NOTICE)** 與 **[`CITATION.cff`](../../CITATION.cff)**）。
