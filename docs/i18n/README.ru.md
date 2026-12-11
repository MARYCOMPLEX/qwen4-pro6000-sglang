<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 на RTX PRO 6000 96GB (SGLang)

**Сфокусированный комплект развертывания модели в один клик: чистый BF16 без квантования (`382+ tok/s`, `746K–823K` контекст), патч инкрементального стриминга tool-calls, опциональный локальный слой OpenAI/Anthropic и 12 решённых проблем Blackwell `sm_120`.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#производительность-инференса-и-развертывания)

<p align="center">
  <b>🌍 Языки:</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <b>Русский</b> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.ar.md">العربية</a> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

</div>

---

## 🌟 Назначение проекта

Репозиторий решает исключительно задачу **развертывания и настройки `Qwen4-35B-A3B` Full BF16 + `DFlash2` на SGLang (RTX PRO 6000 96GB, `sm_120`)** без привязки к внешним туннелям или сетевым шлюзам. Запустите локальный слой (`:8000`) или чистый SGLang (`:8099`, `ENABLE_PROXY=0`) и публикуйте его любым удобным способом.

## 📊 Производительность инференса и развертывания

| Метрика | SGLang по умолчанию | Рекомендуемый (`0.935`) | Макс. контекст (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Точность Веса / KV / Mamba** | BF16 | **100% чистый BF16 (без квант.)** | **100% чистый BF16 (без квант.)** |
| **Чистый BF16 KV-пул** | `361,920` токенов | **`745,536` токенов (~746K)** | **`822,720` токенов (~823K)** |
| **Запас свободной VRAM** | ~3.0 ГБ | **`5.06 ГБ` (0 предупр. Triton)** | `3.18 ГБ` |
| **Пиковая скорость (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Длинный контекст (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Попадание Radix-кэша** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **Tool-call стриминг (50 строк)** | `1` чанк / `1,585 мс` пауза | **`230–243` чанка / `60 мс`** (OAI)<br>**`138` чанков / `29 мс`** (Anthropic) | То же |
| **Время развертывания** | — | **Холодный старт ~12–15 мин** (загрузка ~6 мин + 1-й JIT ~5–8 мин)<br>**Тёплый перезапуск ~2.5 мин** | То же |

## 🚀 Быстрый старт

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# Только чистый SGLang (:8099): ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# Только патч инкрементального стриминга: python patches/patch_qwen4_detector.py
```

## 🧩 12 решённых проблем Blackwell & SGLang

Подробный разбор в **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** (CUDA 13.0, матрица `tilelang`/`flashinfer`/`numpy<2.5`, Rust Radix ABI, первый JIT `sm_120`, Mamba `361K→746K–823K`, флаги DFlash2, очистка 5× `400`, удаление `x-anthropic-billing-header`, патч tool-call стриминга, отключение prefill в `/health`, запас VRAM Triton MoE и проверка мифа `slow tokenizer` — `6.39M tok/s`).

## 🔌 Примеры и лицензия

Примеры: [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) и [`examples/sdk_examples.py`](../../examples/sdk_examples.py). Источники: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv). Лицензия **[Apache License 2.0](../../LICENSE)** (без весов моделей; см. **[`NOTICE`](../../NOTICE)** и **[`CITATION.cff`](../../CITATION.cff)**).
