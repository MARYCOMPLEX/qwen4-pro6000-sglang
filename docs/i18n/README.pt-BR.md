<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 em RTX PRO 6000 96GB (SGLang)

**Kit de implantação automática em produção com um clique, patch de streaming incremental de chamadas de ferramentas (tool-calls), proxy ASGI duplo OpenAI/Anthropic e 12 post-mortems reais em Blackwell `sm_120` — atingindo `382+ tok/s` e `746K–823K` de contexto BF16 puro sem quantização.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#benchmarks-e-medições-ao-vivo)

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

[Início rápido](#início-rápido-em-um-clique) ·
[Benchmarks](#benchmarks-e-medições-ao-vivo) ·
[12 armadilhas resolvidas](#12-armadilhas-reais-de-blackwell--sglang-resolvidas) ·
[Clientes](#integração-com-clientes) ·
[Referências e PI](#referências-citações-e-propriedade-intelectual)

</div>

---

## 🌟 Por que este projeto existe

Executar **100% Full BF16 `Qwen4-35B-A3B`** ([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) ou checkpoint oficial) com decodificação especulativa **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** em uma única **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** entrega **`382+ tok/s`** e **`746K–823K` tokens** em BF16 puro.

Na prática, a implantação padrão enfrenta 12 armadilhas não documentadas: quebra do CUDA 13.2 com Driver 580, conflitos `tilelang`/`flashinfer`/`numpy 2.5`, crash ABI do Rust Radix, contexto travado em `361K`, loops infinitos de compactação em agentes (5 erros `400` + `x-anthropic-billing-header`), congelamentos de **1,6s–14s** no streaming de tool-calls e prefills ocultos no `/health`. Este repositório reúne todas as correções em um kit Apache-2.0 reprodutível.

## ✨ Recursos principais

- **Pilha 100% BF16 sem quantização**: pesos, cache KV, estados Mamba e DFlash2 totalmente em BF16, com offload de PLE em RAM fixada (pinned).
- **Streaming incremental real de tool-calls ([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))**: substitui o buffer de bloco inteiro do `qwen4_detector.py`, reduzindo travamentos de `1.585 ms` para **`29–60 ms` por chunk** (JSON bit a bit idêntico).
- **Proxy ASGI duplo V3.2 ([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))**: autenticação dupla OpenAI/Anthropic, saneamento automático dos 5 erros `400`, remoção de `x-anthropic-billing-header` (**97%–99,9% de acerto no cache Radix**), heartbeat SSE de 15s (anti-Cloudflare 524), descompressão transparente `gzip` e cancelamento imediato na desconexão do cliente.
- **Watchdog estritamente passivo ([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** e **suíte E2E de 8 verificações ([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**.

## 📊 Benchmarks e medições ao vivo

| Métrica | SGLang padrão | Este kit (`0.935`, recomendado) | Contexto máx. (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Precisão Pesos / KV / Mamba** | BF16 | **100% BF16 puro (sem quant.)** | **100% BF16 puro (sem quant.)** |
| **Pool KV BF16 puro** | `361.920` tokens | **`745.536` tokens (~746K)** | **`822.720` tokens (~823K)** |
| **Velocidade de pico (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Acerto de cache Radix (Claude Code)** | `0%` | **`97,1% – 99,9%`** | `97,1% – 99,9%` |
| **Tool-call streaming (50 linhas)** | `1` chunk / `1.585 ms` pausa | **`230–243` chunks / `60 ms`** (OAI)<br>**`138` chunks / `29 ms`** (Anthropic) | Igual |
| **TTFT upload 250 KB intercontinental** | `4.722 ms` | **`3.064 ms` frio / `1.647 ms` cache** (GZIP) | Igual |

## 🚀 Início rápido em um clique

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

Aplicar apenas o patch de streaming incremental em uma instalação SGLang existente:
```bash
python patches/patch_qwen4_detector.py          # Aplica patch + 20 testes automáticos
python patches/patch_qwen4_detector.py --revert # Restaura backup .orig
```

## 🧩 12 armadilhas reais de Blackwell & SGLang resolvidas

Logs completos e análises técnicas em **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**:
1. **CUDA 13.2 quebra Driver 580** → fixação explícita em `cu130` e `torch==2.14.1+cu130`.
2. **Conflito `tilelang` / `flashinfer` / `numpy 2.5`** → matriz de pacotes verificada.
3. **Crash ABI Rust `TreeCoreInitParamsBinding`** → backup `.so` + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`.
4. **Timeout de JIT `sm_120` na 1ª execução** → janela de 900s + pré-compilação `--load-format dummy`.
5. **Contexto preso em `361K` em 96 GB** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K`**.
6. **Erro CLI `--speculative-dflash-draft-kv-ring`** → flags DFlash2 validados.
7. **Loop infinito de compactação (5 erros `400`)** → limpeza e nova tentativa automática no Proxy V3.2.
8. **`0%` de cache no Claude Code** → remoção automática de `x-anthropic-billing-header`.
9. **Congelamento de `1,6s–14s` em tool-calls** → patch incremental (`29–60 ms`).
10. **Prefill GPU oculto a cada 30s no `/health`** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` + checagem via `/v1/models`.
11. **31 avisos Triton MoE por pouca VRAM** → padrão `0.935` (`5,06 GB` livres) + `--chunked-prefill-size 16384`.
12. **Cloudflare IPv6 `SSLEOFError` e upload lento** → decode `gzip`, header `no-transform` e roteamento IPv4.

## 🔌 Integração com clientes

Veja [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh), [`examples/sdk_examples.py`](../../examples/sdk_examples.py), [`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) e [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml).

## 📚 Referências, citações e propriedade intelectual

- Projetos upstream: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv).
- Licença e PI: Todo o código original e documentação são licenciados sob **[Apache License 2.0](../../LICENSE)**. Este repositório **não hospeda nem redistribui pesos de modelos**. Consulte **[`NOTICE`](../../NOTICE)** e **[`CITATION.cff`](../../CITATION.cff)** para avisos legais e citações.
