<div align="center">

# ⚡ Qwen4-35B-A3B フル BF16 + DFlash2 ワンクリック展開キット（RTX PRO 6000 96GB / SGLang）

**単一 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 向けの本番運用デプロイキット。非量子化フル BF16 で `382+ tok/s`・`746K–823K` コンテキストを実現し、ツール呼び出しの逐次ストリーミングパッチ、OpenAI/Anthropic 両対応 ASGI プロキシ、12 件の実測トラブル解決ノウハウを完全収録。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#ベンチマーク実測値)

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

[クイックスタート](#クイックスタート) ·
[ベンチマーク](#ベンチマーク実測値) ·
[解決済み12の落とし穴](#解決済み-12-の-blackwell--sglang-トラブル) ·
[クライアント連携](#クライアント連携claude-code--openai--anthropic) ·
[参考文献と知的財産権](#参考文献引用および知的財産権)

</div>

---

## 🌟 このプロジェクトについて

単一の **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** 上で **100% フル BF16 `Qwen4-35B-A3B`**（[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) 等）と **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** 投機的デコーディングを組み合わせることで、量子化ゼロのまま **`382+ tok/s`** の高速推論と **`746K–823K` トークン** の超長文コンテキストを実現できます。

しかし実際の構築では、CUDA 13.2 とドライバ 580 の不整合、`tilelang`/`flashinfer` 依存衝突、Rust Radix ABI クラッシュ、コンテキストが `361K` で頭打ちになる問題、Claude Code の無限圧縮ループ（5 種の `400` エラー＋課金ヘッダによるキャッシュ破壊）、ツール呼び出し時の **1.6〜14 秒フリーズ**、`/health` による 30 秒ごとの隠れ GPU 推論など、未文書化の落とし穴が多数存在します。本リポジトリはこれらすべてを解決した再現可能な Apache-2.0 キットです。

## ✨ 主な機能

- **非量子化フル BF16 構成**：重み・KV キャッシュ・Mamba 状態・DFlash2 をすべて BF16 で保持し、ピン留めホスト RAM へ Per-Layer Embedding をオフロード。
- **真の逐次ツール呼び出しストリーミングパッチ（[`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py)）**：上流 `qwen4_detector.py` の `<tool_call>` 一括バッファリングを状態機械で置き換え、`1,585ms` の無応答を **`29–60ms` 間隔のリアルタイム出力** に短縮（JSON 出力は 100% ビット完全一致）。
- **V3.2 純粋 ASGI デュアルプロトコルプロキシ（[`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py)）**：
  - OpenAI (`/v1/chat/completions`, `/v1/responses`) と Anthropic (`/v1/messages`) の両認証に対応。
  - Qwen4 SGLang 特有の **5 種の `400 Bad Request`** を自動サニタイズ＆自動リトライ。
  - Claude Code の揮発性 `x-anthropic-billing-header` を自動除去 → **97%–99.9% の Radix プレフィックスキャッシュ命中率**。
  - 15 秒 SSE キープアライブ（Cloudflare 524 対策）、透過的 `gzip` リクエスト解凍、クライアント切断時の即時上流アボートを搭載。
- **完全パッシブ型クラッシュ監視ウォッチドッグ（[`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py)）** と **8 項目自動 E2E 検証スイート（[`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py)）**。

## 📊 ベンチマーク実測値

| 指標 | SGLang デフォルト | 本キット推奨 (`0.935`) | 最大コンテキスト (`0.955`) |
| :--- | :---: | :---: | :---: |
| **重み / KV / Mamba 精度** | BF16 | **100% 純粋 BF16（非量子化）** | **100% 純粋 BF16（非量子化）** |
| **純粋 BF16 KV プール** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **ピークデコード速度 (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Radix キャッシュ命中率 (Claude Code)** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **ツール呼び出し (50行コード)** | `1` chunk / **`1,585ms` 停止** | **`230–243` chunks / `60ms`** (OAI)<br>**`138` chunks / `29ms`** (Anthropic) | 同左 |
| **250 KB 越境アップロード TTFT** | `4,722 ms` | **`3,064 ms` 冷 / `1,647 ms` 命中** (GZIP) | 同左 |

## 🚀 クイックスタート

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

既存の SGLang 環境にツール呼び出しストリーミングパッチのみ適用する場合：
```bash
python patches/patch_qwen4_detector.py          # パッチ適用 + 20件の自動検証
python patches/patch_qwen4_detector.py --revert # 元のファイルに復元
```

## 🧩 解決済み 12 の Blackwell & SGLang トラブル

詳細なエラーログと根本原因は **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** を参照してください：
1. **CUDA 13.2 が Driver 580 を破壊** → `cu130` インデックスと `torch==2.14.1+cu130` を明示固定。
2. **`tilelang` / `flashinfer` / `numpy 2.5` 依存衝突** → 検証済みパッケージ行列で固定。
3. **Rust `TreeCoreInitParamsBinding` ABI クラッシュ** → `.so` 復元＋`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`。
4. **初回 `sm_120` JIT タイムアウト** → 900 秒待機窓＋ダミーロード事前コンパイル対応。
5. **96 GB VRAM でコンテキストが `361K` 止まり** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` で **`746K–823K`** へ拡張。
6. **`--speculative-dflash-draft-kv-ring` 不正引数エラー** → 正しい DFlash2 フラグ群に修正。
7. **コーディング Agent の無限圧縮ループ（5 種の `400`）** → V3.2 プロキシで全自動サニタイズ＆リトライ。
8. **Claude Code キャッシュ命中率 `0%`** → `x-anthropic-billing-header` を自動除去。
9. **ツール呼び出しの `1.6s–14s` フリーズ** → 逐次ストリーミングパッチで `29–60ms` に改善。
10. **`/health` による 30 秒ごとの隠れ GPU Prefill** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0`＋`/v1/models` 監視。
11. **Triton `fused_moe_kernel` 低 VRAM 警告** → 推奨 `0.935`（`5.06 GB` 余裕）＋`--chunked-prefill-size 16384`。
12. **Cloudflare IPv6 `SSLEOFError` とアップロード遅延** → GZIP 透過解凍・`no-transform` ヘッダ・IPv4 ルーティング指針。

## 🔌 クライアント連携（Claude Code / OpenAI / Anthropic）

[`examples/claude_code_env.sh`](../../examples/claude_code_env.sh)、[`examples/sdk_examples.py`](../../examples/sdk_examples.py)、[`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json)、[`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml) をそのままご利用いただけます。

## 📚 参考文献・引用および知的財産権

- 上流プロジェクト：[QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv)。
- ライセンスと権利表記：本リポジトリのすべての独自コード・ドキュメントは **[Apache License 2.0](../../LICENSE)** で公開されています。**モデル重みファイル自体は一切ホスト・再配布していません**。詳細な権利帰属・商標表示は **[`NOTICE`](../../NOTICE)** および **[`CITATION.cff`](../../CITATION.cff)** をご参照ください。
