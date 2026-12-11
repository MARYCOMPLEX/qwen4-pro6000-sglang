<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 en RTX PRO 6000 96GB (SGLang)

**Kit de despliegue automático en producción, parche de streaming incremental para llamadas a herramientas (tool-calls), proxy ASGI dual OpenAI/Anthropic y 12 análisis post-mortem en Blackwell `sm_120` — alcanzando `382+ tok/s` y `746K–823K` de contexto BF16 puro sin cuantización.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#benchmarks-y-mediciones-en-vivo)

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

[Inicio rápido](#inicio-rápido-en-un-clic) ·
[Benchmarks](#benchmarks-y-mediciones-en-vivo) ·
[12 problemas resueltos](#12-problemas-reales-de-blackwell--sglang-resueltos) ·
[Clientes](#integración-de-clientes) ·
[Referencias y PI](#referencias-citas-y-propiedad-intelectual)

</div>

---

## 🌟 Por qué existe este proyecto

Ejecutar **100% BF16 `Qwen4-35B-A3B`** ([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) u oficial) junto con decodificación especulativa **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** en una sola **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** permite alcanzar **`382+ tok/s`** y **`746K–823K` tokens** en BF16 puro.

Sin embargo, el despliegue estándar tropieza con fallos no documentados: incompatibilidad de CUDA 13.2 con Driver 580, conflictos entre `tilelang` y `flashinfer`/`numpy 2.5`, fallos ABI de Rust Radix, límite de contexto en `361K`, bucles infinitos de compactación en agentes (5 errores `400` + `x-anthropic-billing-header`), bloqueos de **1.6s–14s** en streaming de tool-calls y prefills ocultos en `/health`. Este repositorio reúne todas las soluciones en un kit Apache-2.0 reproducible y probado.

## ✨ Características clave

- **Pila 100% BF16 sin cuantización**: Pesos, caché KV, estados Mamba y DFlash2 en BF16 puro, con descarga de embeddings por capa (PLE) a RAM anclada.
- **Streaming incremental real de llamadas a herramientas ([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))**: Reemplaza el búfer de bloque completo de `qwen4_detector.py` reduciendo pausas de `1,585ms` a **`29–60ms` por fragmento** (JSON bit a bit idéntico).
- **Proxy ASGI dual V3.2 ([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))**: Doble autenticación OpenAI/Anthropic, saneamiento automático de los 5 errores `400`, eliminación de `x-anthropic-billing-header` (**97%–99.9% acierto en caché Radix**), latidos SSE cada 15s (anti-Cloudflare 524), descompresión transparente `gzip` y cancelación inmediata ante desconexión del cliente.
- **Watchdog pasivo solo por fallos ([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** y **suite E2E de 8 verificaciones ([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**.

## 📊 Benchmarks y mediciones en vivo

| Métrica | Configuración SGLang por defecto | Este kit (`0.935`, recomendado) | Contexto máx. (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Precisión Pesos / KV / Mamba** | BF16 | **100% BF16 puro (sin cuant.)** | **100% BF16 puro (sin cuant.)** |
| **Pool KV BF16 puro** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **Velocidad pico (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Acierto caché Radix (Claude Code)** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **Tool-call streaming (50 líneas)** | `1` chunk / `1,585ms` pausa | **`230–243` chunks / `60ms`** (OAI)<br>**`138` chunks / `29ms`** (Anthropic) | Igual |
| **TTFT carga 250 KB intercontinental** | `4,722 ms` | **`3,064 ms` frío / `1,647 ms` caché** (GZIP) | Igual |

## 🚀 Inicio rápido en un clic

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

Para aplicar únicamente el parche de streaming incremental sobre un SGLang existente:
```bash
python patches/patch_qwen4_detector.py          # Aplica el parche + 20 pruebas automáticas
python patches/patch_qwen4_detector.py --revert # Restaura .orig limpiamente
```

## 🧩 12 problemas reales de Blackwell & SGLang resueltos

Consulta los registros y trazas completos en **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**:
1. **CUDA 13.2 rompe Driver 580** → fijación estricta a `cu130` y `torch==2.14.1+cu130`.
2. **Choque `tilelang` / `flashinfer` / `numpy 2.5`** → matriz de versiones verificada.
3. **Crash ABI de Rust `TreeCoreInitParamsBinding`** → respaldo `.so` + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`.
4. **Timeout de JIT `sm_120` en primer arranque** → ventana de 900s y precompilación `--load-format dummy`.
5. **Contexto estancado en `361K` en 96 GB** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K`**.
6. **Error CLI `--speculative-dflash-draft-kv-ring`** → conjunto de flags DFlash2 validados.
7. **Bucle infinito de compactación (5 errores `400`)** → saneamiento y reintento automático en Proxy V3.2.
8. **`0%` de caché en Claude Code** → eliminación automática de `x-anthropic-billing-header`.
9. **Congelamiento de tool-calls de `1.6s–14s`** → parche incremental (`29–60ms`).
10. **Prefill GPU oculto cada 30s en `/health`** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` y sondas a `/v1/models`.
11. **31 advertencias Triton MoE por baja VRAM** → margen de `5.06 GB` con `0.935` + `--chunked-prefill-size 16384`.
12. **Errores Cloudflare IPv6 `SSLEOFError` y lentitud de carga** → decodificación `gzip`, cabecera `no-transform` y guía IPv4.

## 🔌 Integración de clientes

Revisa [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh), [`examples/sdk_examples.py`](../../examples/sdk_examples.py), [`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) y [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml).

## 📚 Referencias, citas y propiedad intelectual

- Fuentes oficiales: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv).
- Licencia y PI: El código original y la documentación están bajo **[Apache License 2.0](../../LICENSE)**. Este repositorio **no aloja ni redistribuye pesos de modelos**. Consulta **[`NOTICE`](../../NOTICE)** y **[`CITATION.cff`](../../CITATION.cff)** para avisos de marcas registradas y citas.
