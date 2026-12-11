<div align="center">

# ⚡ RTX PRO 6000 96GB (SGLang) पर Qwen4-35B-A3B फुल BF16 + DFlash2 डिप्लॉयमेंट किट

**वन-क्लिक प्रोडक्शन डिप्लॉयमेंट किट, इंक्रीमेंटल टूल-कॉल स्ट्रीमिंग पैच, डुअल OpenAI/Anthropic ASGI प्रॉक्सी, और 12 वास्तविक Blackwell `sm_120` इंजीनियरिंग पोस्टमॉर्टम — बिना क्वांटाइज़ेशन के `382+ tok/s` और `746K–823K` शुद्ध BF16 कॉन्टेक्स्ट।**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#बेंचमार्क-और-लाइव-माप)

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

[क्विक स्टार्ट](#वन-क्लिक-क्विक-स्टार्ट) ·
[बेंचमार्क](#बेंचमार्क-और-लाइव-माप) ·
[12 हल की गई समस्याएँ](#12-वास्तविक-blackwell--sglang-समस्याएँ-और-समाधान) ·
[क्लाइंट सेटअप](#क्लाइंट-इंटीग्रेशन) ·
[संदर्भ व IP](#संदर्भ-उद्धरण-और-बौद्धिक-संपदा)

</div>

---

## 🌟 यह प्रोजेक्ट क्यों बनाया गया

एकल **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** पर **100% फुल BF16 `Qwen4-35B-A3B`** ([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) या आधिकारिक मॉडल) के साथ **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** स्पेक्युलेटिव डिकोडिंग चलाने पर **`382+ tok/s`** गति और **`746K–823K` टोकन** शुद्ध BF16 कॉन्टेक्स्ट मिलता है।

लेकिन सामान्य डिप्लॉयमेंट में 12 अनडॉक्स्यूमेंटेड रुकावटें आती हैं: Driver 580 पर CUDA 13.2 का टूटना, `tilelang`/`flashinfer`/`numpy 2.5` टकराव, Rust Radix ABI क्रैश, `361K` पर कॉन्टेक्स्ट अटकना, कोडिंग एजेंट्स में अंतहीन कॉम्पैक्शन लूप (5 प्रकार के `400` त्रुटियाँ + `x-anthropic-billing-header`), टूल-कॉल स्ट्रीमिंग का **1.6–14 सेकंड फ्रीज़** होना, और `/health` पर छुपा हुआ GPU प्रीफ़िल। यह Apache-2.0 रिपॉजिटरी उन सभी का पुनरुत्पादनीय समाधान प्रदान करती है।

## ✨ मुख्य विशेषताएँ

- **ज़ीरो-क्वांटाइज़ेशन फुल BF16 स्टैक**: मॉडल वेट्स, KV कैश, Mamba स्टेट और DFlash2 सभी BF16 में, पिन्ड होस्ट RAM में PLE ऑफ़लोड के साथ।
- **रियल-टाइम इंक्रीमेंटल टूल-कॉल स्ट्रीमिंग पैच ([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))**: अपस्ट्रीम `qwen4_detector.py` की संपूर्ण-ब्लॉक बफ़रिंग हटाकर `1,585ms` फ्रीज़ को **`29–60ms` चंक्स** में बदलता है (100% बिट-समान JSON)।
- **V3.2 डुअल-प्रोटोकॉल ASGI प्रॉक्सी ([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))**: OpenAI/Anthropic डुअल ऑथ, सभी 5 `400` त्रुटियों की ऑटो-सफ़ाई, `x-anthropic-billing-header` हटाकर **97%–99.9% Radix कैश हिट**, 15s SSE कीपअलाइव (Cloudflare 524 सुरक्षा), पारदर्शी `gzip` डिकोड और क्लाइंट डिस्कनेक्ट पर तत्काल अबॉर्ट।
- **पूर्णतः पैसिव क्रैश वॉचडॉग ([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** और **8-जाँच E2E सत्यापन सूट ([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**।

## 📊 बेंचमार्क और लाइव माप

| मापदंड | डिफ़ॉल्ट SGLang | यह किट (`0.935`, अनुशंसित) | अधिकतम कॉन्टेक्स्ट (`0.955`) |
| :--- | :---: | :---: | :---: |
| **वेट / KV / Mamba प्रिसीज़न** | BF16 | **100% शुद्ध BF16 (ज़ीरो क्वांट.)** | **100% शुद्ध BF16 (ज़ीरो क्वांट.)** |
| **शुद्ध BF16 KV पूल** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **पीक डिकोड गति (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Radix कैश हिट (Claude Code)** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **टूल-कॉल स्ट्रीमिंग (50 पंक्तियाँ)** | `1` चंक / `1,585ms` फ्रीज़ | **`230–243` चंक्स / `60ms`** (OAI)<br>**`138` चंक्स / `29ms`** (Anthropic) | समान |
| **250 KB इंटरकॉन्टिनेंटल अपलोड TTFT** | `4,722 ms` | **`3,064 ms` कोल्ड / `1,647 ms` कैश्ड** (GZIP) | समान |

## 🚀 वन-क्लिक क्विक स्टार्ट

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

मौजूदा SGLang पर केवल टूल-कॉल स्ट्रीमिंग पैच लगाने हेतु:
```bash
python patches/patch_qwen4_detector.py          # पैच लागू करें + 20 सेल्फ-टेस्ट
python patches/patch_qwen4_detector.py --revert # .orig बैकअप बहाल करें
```

## 🧩 12 वास्तविक Blackwell & SGLang समस्याएँ और समाधान

संपूर्ण लॉग व मूल कारण विश्लेषण **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** में उपलब्ध हैं (CUDA 13.0 पिनिंग, `tilelang`/`flashinfer`/`numpy<2.5` मैट्रिक्स, Rust Radix ABI फ़िक्स, `sm_120` JIT वार्मअप, `361K`→`746K–823K` Mamba ट्यूनिंग, सही DFlash2 फ़्लैग्स, 5 `400` सैनिटाइज़ेशन, बिलिंग हेडर स्ट्रिपिंग, इंक्रीमेंटल टूल-कॉल पैच, `/health` प्रीफ़िल बंद करना, Triton MoE VRAM हेडरूम, और Cloudflare IPv6/GZIP समाधान)।

## 🔌 क्लाइंट इंटीग्रेशन

[`examples/claude_code_env.sh`](../../examples/claude_code_env.sh), [`examples/sdk_examples.py`](../../examples/sdk_examples.py), [`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) और [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml) देखें।

## 📚 संदर्भ, उद्धरण और बौद्धिक संपदा

- अपस्ट्रीम संसाधन: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv)।
- लाइसेंस व IP सूचना: इस रिपॉजिटरी का समस्त मूल कोड और दस्तावेज़ **[Apache License 2.0](../../LICENSE)** के अंतर्गत हैं। यह रिपॉजिटरी **कोई भी मॉडल वेट होस्ट या पुनर्वितरित नहीं करता**। पूर्ण ट्रेडमार्क व तृतीय-पक्ष श्रेय हेतु **[`NOTICE`](../../NOTICE)** और **[`CITATION.cff`](../../CITATION.cff)** देखें।
