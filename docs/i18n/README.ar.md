<div align="center" dir="rtl">

# ⚡ حزمة نشر Qwen4-35B-A3B بدقة BF16 الكاملة + DFlash2 على RTX PRO 6000 96GB (SGLang)

**حزمة نشر إنتاجية بنقرة واحدة، وتصحيح البث التدريجي لاستدعاء الأدوات (Tool-Call Streaming)، ووكيل ASGI مزدوج لـ OpenAI/Anthropic، وتوثيق 12 مشكلة حقيقية في معمارية Blackwell `sm_120` — بسرعة `382+ tok/s` وسياق `746K–823K` بدقة BF16 صافية دون أي تكميم.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#القياسات-والأداء-الفعلي)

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

## 🌟 لماذا أُنشئ هذا المشروع

تشغيل **نموذج `Qwen4-35B-A3B` بدقة BF16 الكاملة 100%** ([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) أو الإصدار الرسمي) مع فك التشفير التخميني **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** على بطاقة واحدة **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** يتيح سرعة **`382+ tok/s`** وسياقًا يصل إلى **`746K–823K` رمزًا** بدقة BF16 الصافية.

في الواقع العملي، يواجه النشر الافتراضي 12 عقبة غير موثّقة: تعارض CUDA 13.2 مع Driver 580، وتصادم `tilelang`/`flashinfer`/`numpy 2.5`، وانهيار Rust Radix ABI، وتقييد السياق عند `361K`، وحلقات الضغط اللانهائية في وكلاء البرمجة (5 أخطاء `400` + `x-anthropic-billing-header`)، وتجمّد البث أثناء استدعاء الأدوات لمدة **1.6–14 ثانية**، وتشغيل `/health` لعمليات GPU خفية كل 30 ثانية. يجمع هذا المستودع كل الحلول في حزمة موثوقة بترخيص Apache-2.0.

## ✨ المزايا الرئيسية

- **مكدس BF16 كامل دون تكميم**: الأوزان وذاكرة KV وحالات Mamba ونموذج DFlash2 كلها بدقة BF16، مع تفريغ PLE إلى ذاكرة RAM المثبتة.
- **بث تدريجي حقيقي لاستدعاء الأدوات ([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))**: يلغي التخزين المؤقت للكتلة الكاملة في `qwen4_detector.py` ويخفض التوقف من `1,585ms` إلى **`29–60ms` لكل جزء** بمطابقة JSON تامة.
- **وكيل ASGI مزدوج V3.2 ([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))**: مصادقة مزدوجة OpenAI/Anthropic، تنظيف تلقائي لـ 5 أخطاء `400`، إزالة `x-anthropic-billing-header` (**نسبة إصابة Radix Cache بين 97% و99.9%**)، نبضات SSE كل 15 ثانية ضد Cloudflare 524، فك ضغط `gzip` تلقائي، وإلغاء فوري عند انقطاع العميل.
- **مراقب صامت لإعادة التشغيل عند التعطل فقط ([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** و**حزمة اختبارات قبول E2E من 8 فحوصات ([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**.

## 📊 القياسات والأداء الفعلي

| المؤشر | الإعداد الافتراضي لـ SGLang | هذه الحزمة (`0.935` موصى به) | أقصى سياق (`0.955`) |
| :--- | :---: | :---: | :---: |
| **دقة الأوزان / KV / Mamba** | BF16 | **BF16 صافي 100%** | **BF16 صافي 100%** |
| **حجم سياق KV الصافي** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **السرعة القصوى (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **إصابة Radix Cache (Claude Code)** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **بث استدعاء الأدوات (50 سطرًا)** | جزء `1` / تجمّد `1,585ms` | **`230–243` جزءًا / `60ms`** (OAI)<br>**`138` جزءًا / `29ms`** (Anthropic) | مطابق |
| **زمن أول رمز لرفع 250 KB** | `4,722 ms` | **`3,064 ms` بارد / `1,647 ms` مخبأ** (GZIP) | مطابق |

## 🚀 التشغيل السريع بنقرة واحدة

</div>

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

```bash
# لتطبيق تصحيح البث التدريجي فقط على خادم SGLang قائم:
python patches/patch_qwen4_detector.py
python patches/patch_qwen4_detector.py --revert
```

<div dir="rtl">

## 🧩 12 مشكلة حقيقية في Blackwell وSGLang تم حلّها

راجع التفاصيل والسجلات الكاملة في **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** (تشمل: تثبيت `cu130`، ومصفوفة `tilelang`/`flashinfer`/`numpy<2.5`، وإصلاح Rust Radix ABI، ومهلة JIT لـ `sm_120`، ورفع السياق من `361K` إلى `746K–823K`، وأعلام DFlash2 الصحيحة، وتنظيف أخطاء `400` الخمسة، وإزالة `x-anthropic-billing-header`، وتصحيح بث الأدوات، وتعطيل prefill `/health`، وموازنة VRAM لـ Triton MoE، وتجاوز انقطاع IPv6 في Cloudflare).

## 🔌 ربط العملاء والأمثلة

انظر [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) و[`examples/sdk_examples.py`](../../examples/sdk_examples.py) و[`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) و[`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml).

## 📚 المراجع والترخيص والملكية الفكرية

- المشاريع والمراجع الأصلية: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv).
- الترخيص والملكية الفكرية: جميع الشيفرات والوثائق الأصلية مرخّصة بموجب **[Apache License 2.0](../../LICENSE)**. **لا يستضيف هذا المستودع أو يعيد توزيع أي أوزان نماذج**. راجع **[`NOTICE`](../../NOTICE)** و**[`CITATION.cff`](../../CITATION.cff)** للإشعارات القانونية والعلامات التجارية.

</div>
