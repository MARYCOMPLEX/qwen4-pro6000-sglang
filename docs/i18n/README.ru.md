<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 на RTX PRO 6000 96GB (SGLang)

**Продакшен-комплект развертывания в один клик, патч потоковой инкрементальной передачи вызовов инструментов (tool-calls), двойной OpenAI/Anthropic ASGI-прокси и 12 разборов реальных сбоев Blackwell `sm_120` — `382+ tok/s` и `746K–823K` чистого BF16-контекста без квантования.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#бенчмарки-и-реальные-замеры)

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

[Быстрый старт](#быстрый-старт-в-один-клик) ·
[Бенчмарки](#бенчмарки-и-реальные-замеры) ·
[12 решённых проблем](#12-решённых-проблем-blackwell--sglang) ·
[Клиенты](#интеграция-клиентов) ·
[Ссылки и ИС](#ссылки-цитирование-и-интеллектуальная-собственность)

</div>

---

## 🌟 Зачем нужен этот проект

Запуск **100% Full BF16 `Qwen4-35B-A3B`** ([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) или официальный чекпоинт) со спекулятивным декодированием **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** на одной видеокарте **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** даёт **`382+ tok/s`** и **`746K–823K` токенов** чистого BF16-контекста.

Однако стандартная установка сталкивается с 12 недокументированными сбоями: несовместимостью CUDA 13.2 с Driver 580, конфликтами `tilelang`/`flashinfer`/`numpy 2.5`, падением Rust Radix ABI, потолком контекста `361K`, бесконечными циклами сжатия в кодинг-агентах (5 ошибок `400` + `x-anthropic-billing-header`), зависаниями tool-call стриминга на **1.6–14 сек** и скрытым GPU-prefill в `/health`. Этот репозиторий автоматизирует все исправления под лицензией Apache-2.0.

## ✨ Ключевые возможности

- **Полный BF16-стек без квантования**: веса, KV-кэш, состояния Mamba и DFlash2 в чистом BF16, с выгрузкой PLE в закреплённую оперативную память.
- **Настоящий инкрементальный стриминг tool-calls ([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))**: заменяет полную буферизацию `<tool_call>` в `qwen4_detector.py`, сокращая паузу с `1,585 мс` до **`29–60 мс` между чанками** (побитово идентичный JSON).
- **Двухпротокольный ASGI-прокси V3.2 ([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))**: двойная авторизация OpenAI/Anthropic, автоисправление всех 5 ошибок `400`, удаление `x-anthropic-billing-header` (**97%–99.9% попаданий в Radix-кэш**), SSE-пинг каждые 15 с (защита от Cloudflare 524), прозрачная распаковка `gzip`-запросов и мгновенная отмена при обрыве клиента.
- **Строго пассивный watchdog ([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** и **8-ступенчатая E2E-проверка ([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**.

## 📊 Бенчмарки и реальные замеры

| Метрика | SGLang по умолчанию | Этот комплект (`0.935`, реком.) | Макс. контекст (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Точность Веса / KV / Mamba** | BF16 | **100% чистый BF16 (без квант.)** | **100% чистый BF16 (без квант.)** |
| **Чистый BF16 KV-пул** | `361,920` токенов | **`745,536` токенов (~746K)** | **`822,720` токенов (~823K)** |
| **Пиковая скорость (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Попадание Radix-кэша (Claude Code)** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **Tool-call стриминг (50 строк)** | `1` чанк / `1,585 мс` пауза | **`230–243` чанка / `60 мс`** (OAI)<br>**`138` чанков / `29 мс`** (Anthropic) | То же |
| **TTFT отправки 250 КБ между континентами** | `4,722 мс` | **`3,064 мс` холодн. / `1,647 мс` кэш** (GZIP) | То же |

## 🚀 Быстрый старт в один клик

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

Применить только патч инкрементального стриминга на существующий SGLang:
```bash
python patches/patch_qwen4_detector.py          # Применить патч + 20 тестов
python patches/patch_qwen4_detector.py --revert # Откатить из .orig
```

## 🧩 12 решённых проблем Blackwell & SGLang

Подробные логи и разборы находятся в **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**:
1. **CUDA 13.2 ломает Driver 580** → жёсткая фиксация `cu130` и `torch==2.14.1+cu130`.
2. **Конфликт `tilelang` / `flashinfer` / `numpy 2.5`** → проверенная матрица пакетов.
3. **Крах Rust ABI `TreeCoreInitParamsBinding`** → восстановление `.so` + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`.
4. **Таймаут первичной JIT-компиляции `sm_120`** → окно 900 с и прогрев `--load-format dummy`.
5. **Контекст зажат на `361K` на 96 ГБ GPU** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K`**.
6. **Ошибка CLI `--speculative-dflash-draft-kv-ring`** → проверенный набор флагов DFlash2.
7. **Бесконечное сжатие агента (5 ошибок `400`)** → автоочистка и повтор в Proxy V3.2.
8. **`0%` кэша в Claude Code** → автоматическое удаление `x-anthropic-billing-header`.
9. **Зависания tool-call на `1.6–14 с`** → инкрементальный патч (`29–60 мс`).
10. **Скрытый GPU-prefill каждые 30 с в `/health`** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` + опрос `/v1/models`.
11. **31 предупреждение Triton MoE о нехватке VRAM** → `0.935` по умолчанию (`5.06 ГБ` запаса) + `--chunked-prefill-size 16384`.
12. **Обрывы Cloudflare IPv6 `SSLEOFError` и медленная загрузка** → декодирование `gzip`, заголовок `no-transform` и маршрутизация IPv4.

## 🔌 Интеграция клиентов

Смотрите [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh), [`examples/sdk_examples.py`](../../examples/sdk_examples.py), [`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) и [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml).

## 📚 Ссылки, цитирование и интеллектуальная собственность

- Проекты и документы: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv).
- Лицензия и ИС: Весь оригинальный код и документация распространяются по лицензии **[Apache License 2.0](../../LICENSE)**. Репозиторий **не хранит и не распространяет веса моделей**. Подробности об авторских правах и товарных знаках приведены в **[`NOTICE`](../../NOTICE)** и **[`CITATION.cff`](../../CITATION.cff)**.
