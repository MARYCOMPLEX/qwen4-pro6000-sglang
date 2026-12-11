<div align="center">

# ⚡ Qwen4-35B-A3B 滿血 BF16 + DFlash2 一鍵部署套件（RTX PRO 6000 96GB / SGLang）

**專為單卡 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 打造之生產級全自動部署倉庫：原生純 BF16 零量化部署、`382+ tok/s` 峰值解碼、`746K–823K` 純 BF16 超長上下文、增量式工具呼叫串流補丁、雙協議 OpenAI/Anthropic ASGI 代理，以及 12 項真實 Blackwell + SGLang 排錯深度復盤。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#實測性能與基準數據)

<p align="center">
  <b>🌍 語言切換：</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <b>繁體中文</b> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.pt-BR.md">Português</a> ·
  <a href="README.ar.md">العربية</a> ·
  <a href="README.hi.md">हिन्दी</a>
</p>

[一鍵快速部署](#一鍵快速部署) ·
[實測基準](#實測性能與基準數據) ·
[12 項真實踩坑](#12-項真實-blackwell--sglang-踩坑與解決方案) ·
[用戶端串接](#用戶端串接claude-code--openai--anthropic) ·
[參考與智慧財產權](#參考引用與智慧財產權聲明)

</div>

---

## 🌟 專案背景與核心價值

在單張 **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** 上運行 **100% 滿血純 BF16 `Qwen4-35B-A3B`**（支援官方版本或社群版 [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)）搭配 **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** 投機解碼，可達成 **`382+ tok/s`** 的極速輸出與 **`746K–823K`** 純 BF16 上下文。

然而直接部署會遭遇驅動/CUDA 版本錯配、`tilelang`/`tvm-ffi` 衝突、Rust Radix ABI 崩潰、Mamba 記憶體鎖死在 `361K`、Agent 因 `400` 與計費標頭陷入無限壓縮、工具呼叫串流卡頓 `1.6s–14s` 以及 `/health` 背景偷跑 GPU 推論等 **12 個無文件記錄的實戰雷區**。本套件將所有解法整合為可重現、含離線測試的 Apache-2.0 開源方案。

## ✨ 核心亮點

- **純 BF16 零量化滿血架構**：權重、KV 快取、Mamba 狀態與 DFlash2 全程 BF16，並啟用鎖頁主機記憶體 PLE 卸載。
- **真正的逐 Token 增量工具呼叫串流（[`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py)）**：徹底消除上游 `qwen4_detector.py` 的整塊緩衝假死（`1,585ms` 停頓 → **`29–60ms` 即時增量分片**），輸出 JSON 逐字節等價。
- **V3.2 純 ASGI 雙協議代理（[`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py)）**：支援 OpenAI 與 Anthropic 雙認證、自動修復 5 類 `400` 錯誤、剝離 `x-anthropic-billing-header`（**97%–99.9% Radix 快取命中**）、15 秒 SSE 心跳防 Cloudflare 524、GZIP 請求體透明解壓，以及客戶端斷線即時中止上游。
- **純被動崩潰重啟看門狗（[`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py)）** 與 **8 項自動化端對端驗收（[`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py)）**。

## 📊 實測性能與基準數據

| 指標 | SGLang 預設配置 | 本套件推薦配置 (`0.935`) | 極限上下文模式 (`0.955`) |
| :--- | :---: | :---: | :---: |
| **權重 / KV / Mamba 精度** | BF16 | **100% 純 BF16（零量化）** | **100% 純 BF16（零量化）** |
| **純 BF16 KV 上下文池** | `361,920` tokens | **`745,536` tokens（~746K）** | **`822,720` tokens（~823K）** |
| **峰值解碼速度（DFlash2）** | ~318 tok/s | **`382+ tok/s`**（`accept len = 5.53`） | `300–373 tok/s` |
| **Radix 前綴快取命中（Claude Code）** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **工具呼叫串流（50 行程式碼）** | `1` 分片 / `1,585ms` 假死 | **`230–243` 分片 / `60ms`**（OAI）<br>**`138` 分片 / `29ms`**（Anthropic） | 同左 |
| **250 KB 跨洲上傳首字延遲** | `4,722 ms` | **`3,064 ms` 冷算 / `1,647 ms` 命中**（GZIP） | 同左 |

## 🚀 一鍵快速部署

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

僅需對現有 SGLang 安裝增量工具串流補丁：
```bash
python patches/patch_qwen4_detector.py          # 套用補丁並執行 20 組自檢
python patches/patch_qwen4_detector.py --revert # 還原 .orig 備份
```

## 🧩 12 項真實 Blackwell & SGLang 踩坑與解決方案

完整紀錄與錯誤堆疊詳見 **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**：
1. **CUDA 13.2 破壞 Driver 580** → 強制鎖定 `cu130` 與 `torch==2.14.1+cu130`。
2. **`tilelang` / `flashinfer` / `numpy 2.5` 衝突** → 鎖定黃金版本矩陣（`flashinfer-python==0.7.6.post1`、`tilelang==0.1.16`、`apache-tvm-ffi==0.1.12`、`numpy<2.5`）。
3. **Rust `TreeCoreInitParamsBinding` ABI 崩潰** → 還原 `.so` 並設定 `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`。
4. **首次 `sm_120` JIT 編譯超時** → 900 秒預熱視窗與 `--load-format dummy` 預編譯模式。
5. **96 GB 顯存僅有 `361K` 上下文** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` 解放至 **`746K–823K`**。
6. **`--speculative-dflash-draft-kv-ring` 報錯** → 改用已驗證之 DFlash2 CLI 參數組。
7. **Agent 無限壓縮迴圈（5 類 `400` 錯誤）** → V3.2 代理自動清洗參數並裁剪重試。
8. **Claude Code 快取命中率歸零** → 自動剝離易變之 `x-anthropic-billing-header`。
9. **工具呼叫串流卡死 `1.6s–14s`** → 狀態機增量補丁降至 `29–60ms`。
10. **`/health` 每 30 秒偷跑 GPU 推論** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` 並改探 `/v1/models`。
11. **Triton MoE 低顯存告警** → 預設 `0.935`（保留 `5.06 GB` 餘量）與 `--chunked-prefill-size 16384`。
12. **Cloudflare IPv6 `SSLEOFError` 與上傳延遲** → V3.2 支援 GZIP 解壓、防轉換標頭與 IPv4 路由建議。

## 🔌 用戶端串接（Claude Code / OpenAI / Anthropic）

請參考 [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh)、[`examples/sdk_examples.py`](../../examples/sdk_examples.py)、[`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json) 與 [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml)。

## 📚 參考引用與智慧財產權聲明

- 上游資源：[QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv)。
- 授權與聲明：所有原創程式碼與文件採 **[Apache License 2.0](../../LICENSE)** 授權；本倉庫**不代管或散布任何模型權重**。完整第三方歸屬與商標免責聲明請見 **[`NOTICE`](../../NOTICE)** 與 **[`CITATION.cff`](../../CITATION.cff)**。
