<div align="center">

# ⚡ RTX PRO 6000 96GB (SGLang) पर Qwen4-35B-A3B फुल BF16 + DFlash2 मॉडल डिप्लॉयमेंट किट

**केवल मॉडल डिप्लॉयमेंट और परफॉर्मेंस पर केंद्रित वन-क्लिक किट: बिना क्वांटाइज़ेशन के शुद्ध BF16 (`382+ tok/s`, `746K–823K` कॉन्टेक्स्ट), इंक्रीमेंटल टूल-कॉल स्ट्रीमिंग पैच, वैकल्पिक लोकल OpenAI/Anthropic लेयर और 12 हल की गई Blackwell `sm_120` समस्याएँ।**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#इंफ़रेंस-और-डिप्लॉयमेंट-प्रदर्शन)

<p align="center">
  <b>🌍 भाषाएँ:</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.ar.md">العربية</a> ·
  <b>हिन्दी</b>
</p>

</div>

---

## 🌟 प्रोजेक्ट का उद्देश्य

यह रिपॉजिटरी किसी भी बाहरी नेटवर्क या टनल आर्किटेक्चर को थोपे बिना, पूरी तरह **सिंगल RTX PRO 6000 96GB (`sm_120`) पर फुल BF16 `Qwen4-35B-A3B` + `DFlash2` मॉडल डिप्लॉयमेंट** पर केंद्रित है। लोकल `:8000` या सीधे SGLang `:8099` (`ENABLE_PROXY=0`) चलाएँ और अपनी आवश्यकता अनुसार उपयोग करें।

## 📊 इंफ़रेंस और डिप्लॉयमेंट प्रदर्शन

| मापदंड | डिफ़ॉल्ट SGLang | अनुशंसित (`0.935`) | अधिकतम कॉन्टेक्स्ट (`0.955`) |
| :--- | :---: | :---: | :---: |
| **वेट / KV / Mamba प्रिसीज़न** | BF16 | **100% शुद्ध BF16 (ज़ीरो क्वांट.)** | **100% शुद्ध BF16 (ज़ीरो क्वांट.)** |
| **शुद्ध BF16 KV पूल** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **फ़्री VRAM हेडरूम** | ~3.0 GB | **`5.06 GB` (0 Triton चेतावनी)** | `3.18 GB` |
| **पीक डिकोड गति (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **लॉन्ग कॉन्टेक्स्ट (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Radix कैश हिट** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **टूल-कॉल स्ट्रीमिंग (50 पंक्तियाँ)** | `1` चंक / `1,585ms` फ्रीज़ | **`230–243` चंक्स / `60ms`** (OAI)<br>**`138` चंक्स / `29ms`** (Anthropic) | समान |
| **डिप्लॉयमेंट और रीस्टार्ट समय** | — | **कोल्ड डिप्लॉय ~12–15 मिनट** (डाउनलोड ~6 मि. + पहला JIT ~5–8 मि.)<br>**वॉर्म रीस्टार्ट ~2.5 मिनट** | समान |

## 🚀 क्विक स्टार्ट

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# केवल डायरेक्ट SGLang (:8099): ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# केवल इंक्रीमेंटल टूल-कॉल पैच: python patches/patch_qwen4_detector.py
```

## 🧩 12 वास्तविक Blackwell & SGLang समस्याएँ और समाधान

संपूर्ण विवरण **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** में हैं (CUDA 13.0 पिनिंग, `tilelang`/`flashinfer`/`numpy<2.5` मैट्रिक्स, Rust Radix ABI, पहला `sm_120` JIT, `361K→746K–823K` Mamba ट्यूनिंग, सही DFlash2 फ़्लैग्स, 5× `400` सैनिटाइज़ेशन, `x-anthropic-billing-header` स्ट्रिपिंग, इंक्रीमेंटल टूल-कॉल पैच, `/health` प्रीफ़िल बंद करना, Triton MoE VRAM हेडरूम और `slow tokenizer` चेतावनी का `6.39M tok/s` खंडन)।

## 🔌 उदाहरण और लाइसेंस

[`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) और [`examples/sdk_examples.py`](../../examples/sdk_examples.py) देखें। अपस्ट्रीम: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv)। **[Apache License 2.0](../../LICENSE)** (कोई मॉडल वेट शामिल नहीं; **[`NOTICE`](../../NOTICE)** और **[`CITATION.cff`](../../CITATION.cff)** देखें)।
