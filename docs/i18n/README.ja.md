<div align="center">

# ⚡ Qwen4-35B-A3B フル BF16 + DFlash2 モデル展開キット（RTX PRO 6000 96GB / SGLang）

**単一 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 向けの純粋なモデル展開・最適化キット：非量子化フル BF16 で `382+ tok/s`・`746K–823K` コンテキストを実現し、逐次ツール呼び出しストリーミングパッチ、任意のローカル OpenAI/Anthropic 互換レイヤ、12 件の推論基盤トラブル解決を網羅。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#ベンチマークおよび展開パフォーマンス)

<p align="center">
  <b>🌍 言語:</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <b>日本語</b> ·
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

## 🌟 プロジェクトの目的

本リポジトリは特定の外部ネットワーク構成に依存せず、**単一 RTX PRO 6000 96GB (`sm_120`) でのフル BF16 `Qwen4-35B-A3B` + `DFlash2` モデル展開そのもの**に特化しています。ローカル `:8000`（互換レイヤ）またはネイティブ SGLang `:8099`（`ENABLE_PROXY=0`）を起動し、任意の構成で公開・利用できます。

## 📊 ベンチマークおよび展開パフォーマンス

| 指標 | SGLang デフォルト | 推奨構成 (`0.935`) | 最大コンテキスト (`0.955`) |
| :--- | :---: | :---: | :---: |
| **重み / KV / Mamba 精度** | BF16 | **100% 純粋 BF16（非量子化）** | **100% 純粋 BF16（非量子化）** |
| **純粋 BF16 KV プール** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **空き VRAM 余裕** | ~3.0 GB | **`5.06 GB`（Triton 警告ゼロ）** | `3.18 GB` |
| **ピークデコード速度 (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **長文デコード (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Radix キャッシュ命中率** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **ツール呼び出し (50行コード)** | `1` chunk / `1,585ms` 停止 | **`230–243` chunks / `60ms`** (OAI)<br>**`138` chunks / `29ms`** (Anthropic) | 同左 |
| **展開・起動時間** | — | **初回コールド展開 ~12–15 分**（並列DL ~6分 + 初回JIT ~5–8分）<br>**ウォーム再起動 ~2.5 分** | 同左 |

## 🚀 クイックスタート

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# プロキシ無しで SGLang (:8099) のみ起動: ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# 既存の SGLang へ逐次ツール呼び出しパッチのみ適用: python patches/patch_qwen4_detector.py
```

## 🧩 解決済み 12 の Blackwell & SGLang トラブル

詳細は **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** を参照してください（CUDA 13.0 固定、`tilelang`/`flashinfer`/`numpy<2.5` 行列、Rust Radix ABI、初回 `sm_120` JIT、`361K→746K–823K` Mamba 調整、DFlash2 CLI フラグ、5 種の `400` 自動サニタイズ、課金ヘッダ除去、ツール呼び出し逐次パッチ、`/health` 隠れ GPU 推論無効化、Triton MoE VRAM 余裕、`Using a slow tokenizer` 誤警告の実測検証 `6.39M tok/s`）。

## 🔌 クライアント例とライセンス

[`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) および [`examples/sdk_examples.py`](../../examples/sdk_examples.py) をご参照ください。上流：[QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv)。ライセンスは **[Apache License 2.0](../../LICENSE)**（モデル重みは含みません。詳細は **[`NOTICE`](../../NOTICE)**・**[`CITATION.cff`](../../CITATION.cff)**）。
