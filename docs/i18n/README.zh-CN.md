<div align="center">

# ⚡ Qwen4-35B-A3B 满血 BF16 + DFlash2 模型一键部署套件（RTX PRO 6000 96GB / SGLang）

**面向单卡 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 的纯模型部署与性能优化仓库：原生满血 BF16 零量化部署、`382+ tok/s` 峰值解码、`746K–823K` 纯 BF16 超长上下文、增量式工具调用流式补丁、可选本地 OpenAI/Anthropic 兼容层，以及 12 个真实 Blackwell + SGLang 踩坑深度复盘。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#实测推理与部署性能)
[![Tool Streaming](https://img.shields.io/badge/Tool_Streaming-29–60ms_增量流式-00C7B7)](../../patches/patch_qwen4_detector.py)

<p align="center">
  <b>🌍 语言切换：</b>
  <a href="../../README.md">English</a> ·
  <b>简体中文</b> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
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

[一键快速部署](#一键快速部署) ·
[实测推理与部署性能](#实测推理与部署性能) ·
[12 个真实踩坑](#12-个真实-blackwell--sglang-踩坑与解决方案) ·
[客户端调用](#客户端调用curl--openai--anthropic--claude-code) ·
[参考引用与知识产权](#参考引用与知识产权声明)

</div>

---

## 🌟 为什么创建这个项目

在单张 **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** 上运行 **100% 满血纯 BF16 `Qwen4-35B-A3B`**（官方权重或社区版 [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)）叠加 **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** 投机解码，可在零量化的前提下跑出 **`382+ tok/s`** 解码速度与 **`746K–823K`** 纯 BF16 上下文。

但直接裸跑模型会踩中一连串无文档记录的深坑：CUDA 13.2 搞崩 Driver 580、`tilelang`/`flashinfer`/`numpy 2.5` 冲突、Rust Radix ABI 崩溃、96 GB 显存被压死在 `361K`、5 类 `encoding_qwen4.py` `400` 报错与计费头破坏缓存导致 Agent 无限循环压缩、`qwen4_detector.py` 工具调用整块假死 **1.6–14 秒**、`/health` 隐藏触发 GPU 推理等。**本仓库专注模型部署本身，不绑定任何外部网络架构——拉起本地 `:8000` 或原生 SGLang `:8099` 后，按你自己的方式接入即可。**

---

## ✨ 核心特性

- **零量化满血 BF16 引擎**：权重、KV 缓存、Mamba 状态与 DFlash2 全程纯 BF16，结合锁页主机内存 PLE 卸载（`--ple-offload-embedding --ple-offload-backend pinned` + `SGLANG_ENABLE_QWEN4_PLE_FUSION=1`）。
- **逐 Token 增量式工具调用流式补丁（[`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py)）**：替换上游整块 `<tool_call>` 缓冲解析，将 `1,585ms` 假死优化至 **`29–60ms` 实时分片**（JSON 逐字节完全一致）。
- **可选本地 OpenAI/Anthropic 兼容层（[`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py)，`ENABLE_PROXY=1|0`）**：自动清洗 5 类 Qwen4 SGLang `400` 报错、剥离易变 `x-anthropic-billing-header`（**97%–99.9% Radix 前缀缓存命中**）、断连即时中止上游避免僵尸 GPU 任务。
- **纯被动崩溃重启看门狗（[`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py)）**（仅探测 `/v1/models`，零 GPU 消耗）与 **8 项自动化验收脚本（[`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py)）**。

---

## 📊 实测推理与部署性能

测试环境：单卡 **NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`, PCIe Gen5 x16, Driver `580.82.07`, CUDA `13.0`, 176 GiB 主机内存)**，模型 `yanauto/Qwen4-35B-A3B-Heretic` (BF16) + `RadixArk/Qwen4-35B-A3B-Dflash2` (BF16)：

### 推理与服务性能

| 指标 | SGLang 默认配置 | 推荐配置 (`--mem-fraction-static 0.935`) | 极限上下文 (`0.955`) |
| :--- | :---: | :---: | :---: |
| **权重 / KV / Mamba 精度** | BF16 | **100% 纯 BF16（零量化）** | **100% 纯 BF16（零量化）** |
| **纯 BF16 KV 上下文池** | `361,920` tokens | **`745,536` tokens（~746K）** | **`822,720` tokens（~823K）** |
| **初始化后显存余量** | ~3.0 GB | **`5.06 GB`（零 Triton 显存告警）** | `3.18 GB` |
| **峰值解码速度（DFlash2）** | ~318 tok/s | **`382+ tok/s`**（`accept len = 5.53`） | `300–373 tok/s` |
| **长上下文解码（90K–166K）** | — | **`130–265 tok/s`**（`accept len 2.0–3.5`） | `120–265 tok/s` |
| **冷 Prefill（41K–55K）** | ~2.0 s | **`1.5–2.0 s`**（~24K–35K tok/s） | `1.5–2.0 s` |
| **Radix 前缀缓存命中（Agent）** | `0%`（被计费头破坏） | **`97.1% – 99.9%`**（166K+ 实测） | `97.1% – 99.9%` |
| **工具调用流式（50 行代码）** | `1` 分片 / **`1,585ms` 假死** | **`230–243` 分片 / `60ms`**（OAI）<br>**`138` 分片 / `29ms`**（Anthropic） | 同左 |
| **分词器速度（82.6K Tokens）** | `13.0 ms`（`6.39M tok/s`） | `13.0 ms`（`6.39M tok/s`） | `13.0 ms` |

### 冷部署与热重启耗时

| 阶段 | 实测耗时 | 说明 |
| :--- | :---: | :--- |
| **HF Xet 并行下载权重** | `~6 分钟` | 与 `.venv` 环境构建并行运行（BF16 主模型 + DFlash2） |
| **隔离 `uv` 环境 + 打补丁** | `~2–3 分钟` | 锁死 CUDA 13.0 + FlashInfer + TileLang + 增量流式补丁 |
| **首次 Blackwell `sm_120` JIT** | `~5–8 分钟` | 一次性编译 `cub_topk.cu` / FlashInfer / MoE 内核 |
| **首次冷部署总计** | **`~12–15 分钟`** | 含权重下载 + 环境构建 + 首次 JIT + 8 项自动验收 |
| **热重启加载（已有缓存）** | **`~2.5 分钟`** | 加载权重 + 锁页 PLE 映射 + 解码 CUDA Graph 捕获 |

---

## 🚀 一键快速部署

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

常用可选模式：
```bash
# 1. 纯裸跑 SGLang（不启用代理层，直接监听 :8099，仍含增量工具流式补丁）
ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh

# 2. 切换其他 Qwen4 权重或开启 823K 极限纯 BF16 上下文
MODEL_REPO="yanauto/Qwen4-35B-A3B-Heretic" MEM_FRACTION_STATIC=0.955 bash scripts/deploy_qwen4_pro6000.sh

# 3. 仅给现有 SGLang 环境打工具调用增量流式补丁（随时可 --revert 还原）
python patches/patch_qwen4_detector.py
python patches/patch_qwen4_detector.py --revert
```

---

## 🧩 12 个真实 Blackwell & SGLang 踩坑与解决方案

完整日志与堆栈分析请参阅 **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**：
1. **CUDA 13.2 破坏 Driver 580** → 锁死 `cu130` 与 `torch==2.14.1+cu130`。
2. **`tilelang` / `flashinfer` / `numpy 2.5` 依赖撕裂** → 锁死黄金版本矩阵（`flashinfer-python==0.7.6.post1`、`tilelang==0.1.16`、`apache-tvm-ffi==0.1.12`、`numpy<2.5`）。
3. **Rust `TreeCoreInitParamsBinding` ABI 崩溃** → 保护还原 `.so` + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`。
4. **首次 `sm_120` JIT 编译超时** → 900s 等待窗口 + 可选 `--load-format dummy` 预编译。
5. **96 GB 显存上下文被锁死在 `361K`** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K` BF16**。
6. **`--speculative-dflash-draft-kv-ring` 报错** → 使用验证通过的 DFlash2 CLI 参数组。
7. **Agent 无限循环压缩（5 类 `400` 陷阱）** → 兼容层自动清洗 `reasoning_effort`、顶层 `thinking`、工具历史 JSON 及 `max_tokens` 裁剪重试。
8. **Claude Code 前缀缓存命中率 `0%`** → 自动剥离易变的 `x-anthropic-billing-header`（**97%–99.9% 命中**）。
9. **工具调用流式假死 `1.6s–14s`** → 增量状态机补丁优化至 **`29–60ms`**。
10. **`/health` 隐藏触发 GPU 1-token Prefill** → 设置 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` 且改探 `/v1/models`。
11. **31 次 Triton `fused_moe_kernel` 低显存告警** → 推荐 `0.935`（`5.06 GB` 安全余量）+ `--chunked-prefill-size 16384`。
12. **`Using a slow tokenizer` 虚惊告警** → 实测 `Qwen4Tokenizer` 底层为 Rust `tiktoken`（`6.39M tok/s`，`13.0 ms` 编 82.6K token），可放心忽略。

---

## 🔌 客户端调用（cURL / OpenAI / Anthropic / Claude Code）

请参阅本地示例 [`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) 与 [`examples/sdk_examples.py`](../../examples/sdk_examples.py)（默认指向 `http://127.0.0.1:8000`）。

---

## 📚 参考引用与知识产权声明

- 上游项目与论文：[QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv)。
- 许可与声明：原创脚本、补丁、代理与文档均采用 **[Apache License 2.0](../../LICENSE)** 开源；本仓库**不托管也不分发任何模型权重**。完整第三方归属与商标说明见 **[`NOTICE`](../../NOTICE)** 与 **[`CITATION.cff`](../../CITATION.cff)**。
