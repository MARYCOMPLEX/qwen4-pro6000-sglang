<div align="center">

# ⚡ Qwen4-35B-A3B Full BF16 + DFlash2 sur RTX PRO 6000 96 Go (SGLang)

**Kit de déploiement production en un clic, correctif de streaming incrémental d'appels d'outils, proxy ASGI double OpenAI/Anthropic et 12 retours d'expérience Blackwell `sm_120` — jusqu'à `382+ tok/s` et `746K–823K` de contexte BF16 pur sans quantification.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#benchmarks-et-mesures-réelles)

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

[Démarrage rapide](#démarrage-rapide-en-un-clic) ·
[Benchmarks](#benchmarks-et-mesures-réelles) ·
[12 pièges résolus](#12-pièges-blackwell--sglang-résolus) ·
[Clients](#intégration-des-clients) ·
[Références & PI](#références-citations-et-propriété-intellectuelle)

</div>

---

## 🌟 Pourquoi ce projet existe

Exécuter **100 % BF16 `Qwen4-35B-A3B`** ([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) ou checkpoint officiel) avec le décodage spéculatif **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** sur une seule **NVIDIA RTX PRO 6000 Blackwell 96 Go (`sm_120`)** atteint **`382+ tok/s`** et **`746K–823K` tokens** en BF16 pur.

En pratique, un déploiement brut échoue sur 12 pièges non documentés : rupture CUDA 13.2 / Driver 580, conflits `tilelang`/`flashinfer`/`numpy 2.5`, crash ABI Rust Radix, plafond à `361K`, boucles infinies de compaction (5 erreurs `400` + `x-anthropic-billing-header`), gel de **1,6s–14s** sur le streaming d'outils et pré-remplissages GPU cachés sur `/health`. Ce dépôt industrialise l'ensemble sous licence Apache-2.0.

## ✨ Fonctionnalités clés

- **Pile 100 % BF16 sans quantification** : poids, cache KV, états Mamba et DFlash2 en BF16 intégral, avec déchargement PLE en RAM épinglée.
- **Streaming incrémental réel des appels d'outils ([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))** : supprime la mise en tampon complète de `<tool_call>` et réduit le gel de `1 585 ms` à **`29–60 ms` par bloc** (JSON strictement identique au bit près).
- **Proxy ASGI double protocole V3.2 ([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))** : double authentification OpenAI/Anthropic, assainissement automatique des 5 erreurs `400`, suppression de `x-anthropic-billing-header` (**97 %–99,9 % de succès cache Radix**), keepalive SSE 15 s (anti-Cloudflare 524), décompression `gzip` transparente et annulation immédiate en cas de déconnexion client.
- **Watchdog strictement passif ([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** et **suite d'acceptation E2E en 8 tests ([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**.

## 📊 Benchmarks et mesures réelles

| Métrique | SGLang par défaut | Ce kit (`0.935`, recommandé) | Contexte max (`0.955`) |
| :--- | :---: | :---: | :---: |
| **Précision Poids / KV / Mamba** | BF16 | **100 % BF16 pur (zéro quant.)** | **100 % BF16 pur (zéro quant.)** |
| **Pool KV BF16 pur** | `361 920` tokens | **`745 536` tokens (~746K)** | **`822 720` tokens (~823K)** |
| **Débit pic (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Taux de cache Radix (Claude Code)** | `0 %` | **`97,1 % – 99,9 %`** | `97,1 % – 99,9 %` |
| **Tool-call streaming (50 lignes)** | `1` chunk / `1 585 ms` gel | **`230–243` chunks / `60 ms`** (OAI)<br>**`138` chunks / `29 ms`** (Anthropic) | Identique |
| **TTFT envoi 250 Ko intercontinental** | `4 722 ms` | **`3 064 ms` froid / `1 647 ms` cache** (GZIP) | Identique |

## 🚀 Démarrage rapide en un clic

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

Appliquer uniquement le correctif de streaming d'outils sur un SGLang existant :
```bash
python patches/patch_qwen4_detector.py          # Applique le patch + 20 tests unitaires
python patches/patch_qwen4_detector.py --revert # Restaure la sauvegarde .orig
```

## 🧩 12 pièges Blackwell & SGLang résolus

Post-mortem complet avec journaux dans **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** :
1. **CUDA 13.2 casse Driver 580** → épinglage `cu130` et `torch==2.14.1+cu130`.
2. **Conflit `tilelang` / `flashinfer` / `numpy 2.5`** → matrice de paquets verrouillée.
3. **Crash ABI Rust `TreeCoreInitParamsBinding`** → sauvegarde `.so` + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`.
4. **Timeout JIT `sm_120` initial** → fenêtre 900 s et précompilation `--load-format dummy`.
5. **Contexte bloqué à `361K` sur 96 Go** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K`**.
6. **Erreur CLI `--speculative-dflash-draft-kv-ring`** → jeu d'options DFlash2 vérifié.
7. **Boucle infinie de compaction (5 erreurs `400`)** → nettoyage et relance automatique par le proxy V3.2.
8. **`0 %` de cache dans Claude Code** → suppression automatique de `x-anthropic-billing-header`.
9. **Gel de `1,6s–14s` des tool-calls** → correctif incrémental (`29–60 ms`).
10. **Prefill GPU caché toutes les 30 s sur `/health`** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` et sonde `/v1/models`.
11. **31 alertes Triton MoE VRAM faible** → valeur par défaut `0.935` (`5,06 Go` libres) + `--chunked-prefill-size 16384`.
12. **Cloudflare IPv6 `SSLEOFError` et latence d'upload** → décompression `gzip`, en-tête `no-transform` et routage IPv4.

## 🔌 Intégration des clients

Voir [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh), [`examples/sdk_examples.py`](../../examples/sdk_examples.py), [`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) et [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml).

## 📚 Références, citations et propriété intellectuelle

- Projets amont : [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv).
- Licence et PI : Tout le code et la documentation originaux sont publiés sous **[Apache License 2.0](../../LICENSE)**. Ce dépôt **n'héberge ni ne redistribue aucun poids de modèle**. Voir **[`NOTICE`](../../NOTICE)** et **[`CITATION.cff`](../../CITATION.cff)** pour les mentions de marques et attributions.
