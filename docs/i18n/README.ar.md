<div align="center" dir="rtl">

# ⚡ حزمة نشر نموذج Qwen4-35B-A3B بدقة BF16 الكاملة + DFlash2 على RTX PRO 6000 96GB (SGLang)

**حزمة مخصصة لنشر النموذج بأقصى أداء بنقرة واحدة: دقة BF16 صافية دون تكميم (`382+ tok/s`، سياق `746K–823K`)، وتصحيح البث التدريجي لاستدعاء الأدوات، وطبقة توافق محلية اختيارية لـ OpenAI/Anthropic، وتوثيق 12 مشكلة حقيقية في Blackwell `sm_120`.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#أداء-الاستدلال-والنشر)

<p align="center" dir="ltr">
  <b>🌍 Languages:</b>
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
  <b>العربية</b> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

</div>

---

<div dir="rtl">

## 🌟 نطاق المشروع

يركّز هذا المستودع بالكامل على **نشر وتشغيل نموذج `Qwen4-35B-A3B` بدقة BF16 الكاملة + `DFlash2` عبر SGLang على بطاقة RTX PRO 6000 96GB (`sm_120`)** دون فرض أي أنفاق أو بنية شبكة خارجية. شغّل الطبقة المحلية (`:8000`) أو SGLang مباشرة (`:8099` عبر `ENABLE_PROXY=0`) واربطه بالطريقة التي تناسب بنيتك.

## 📊 أداء الاستدلال والنشر

| المؤشر | الإعداد الافتراضي لـ SGLang | الموصى به (`0.935`) | أقصى سياق (`0.955`) |
| :--- | :---: | :---: | :---: |
| **دقة الأوزان / KV / Mamba** | BF16 | **BF16 صافي 100%** | **BF16 صافي 100%** |
| **حجم سياق KV الصافي** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **الهامش الحر في VRAM** | ~3.0 GB | **`5.06 GB` (0 تحذيرات Triton)** | `3.18 GB` |
| **السرعة القصوى (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **السياق الطويل (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **إصابة Radix Cache** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **بث استدعاء الأدوات (50 سطرًا)** | جزء `1` / تجمّد `1,585ms` | **`230–243` جزءًا / `60ms`** (OAI)<br>**`138` جزءًا / `29ms`** (Anthropic) | مطابق |
| **زمن النشر والتشغيل** | — | **النشر البارد ~12–15 دقيقة** (تنزيل ~6 د + JIT أول ~5–8 د)<br>**إعادة التشغيل الدافئ ~2.5 دقيقة** | مطابق |

## 🚀 التشغيل السريع

</div>

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# تشغيل SGLang المباشر فقط (:8099): ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# تطبيق تصحيح البث التدريجي فقط: python patches/patch_qwen4_detector.py
```

<div dir="rtl">

## 🧩 12 مشكلة حقيقية في Blackwell وSGLang تم حلّها

انظر التحليل الكامل في **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** (تثبيت CUDA 13.0، ومصفوفة `tilelang`/`flashinfer`/`numpy<2.5`، وإصلاح Rust Radix ABI، وJIT الأول لـ `sm_120`، ورفع السياق `361K→746K–823K`، وأعلام DFlash2، وتنظيف أخطاء `400` الخمسة، وإزالة `x-anthropic-billing-header`، وتصحيح بث الأدوات، وتعطيل prefill `/health`، وهامش Triton MoE، وتفنيد تحذير `slow tokenizer` بسرعة `6.39M tok/s`).

## 🔌 الأمثلة والترخيص

انظر [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) و[`examples/sdk_examples.py`](../../examples/sdk_examples.py). المراجع: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv). مرخّص بموجب **[Apache License 2.0](../../LICENSE)** (لا يحتوي على أوزان نماذج؛ راجع **[`NOTICE`](../../NOTICE)** و**[`CITATION.cff`](../../CITATION.cff)**).

</div>
