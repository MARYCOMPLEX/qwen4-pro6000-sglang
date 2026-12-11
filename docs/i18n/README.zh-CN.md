<div align="center">

# ⚡ Qwen4-35B-A3B 满血 BF16 + DFlash2 一键部署套件（RTX PRO 6000 96GB / SGLang）

**面向单卡 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 的生产级全自动部署仓库：原生纯 BF16 零量化部署、`382+ tok/s` 峰值解码、`746K–823K` 纯 BF16 超长上下文、增量式工具调用流式补丁、双协议 OpenAI/Anthropic ASGI 代理，以及 12 个真实 Blackwell + SGLang 踩坑深度复盘。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#实测性能与基准数据)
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
[系统架构](#系统架构) ·
[实测基准](#实测性能与基准数据) ·
[12 个真实踩坑](#12-个真实-blackwell--sglang-踩坑与解决方案) ·
[客户端接入](#客户端接入claude-code--openai--anthropic) ·
[参考引用与知识产权](#参考引用与知识产权声明)

</div>

---

## 🌟 为什么创建这个项目

在单张 **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** 上运行 **100% 满血纯 BF16 `Qwen4-35B-A3B`**（支持官方权重或社区无审查版 [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)）并叠加 **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** 投机解码，可以释放惊人的 **`382+ tok/s`** 解码速度与 **`746K–823K`** 纯 BF16 上下文容量。

**但在真实生产环境中，直接裸跑会连续撞上一连串无文档记录的深坑：**
- `cuda-toolkit 13.2` 会直接搞崩 Driver 580 (`CUDA 13.0`) 宿主机；
- `tilelang` 与 `flashinfer-python` 存在 `apache-tvm-ffi` 和 `numpy 2.5` 版本撕裂冲突；
- 覆盖 Qwen4 对应的 SGLang commit 会触发 Rust `TreeCoreInitParamsBinding` ABI 崩溃；
- 默认 Mamba 槽位与 Prefill CUDA Graph 会把 96 GB 显存的上下文压死在 `361K`，浪费一半以上空间；
- Claude Code / Cline / Roo / OpenCode 等 Agent 会因为 `encoding_qwen4.py` 的 5 类 `400 Bad Request` 陷阱以及 `x-anthropic-billing-header` 破坏前缀缓存而陷入**无限循环压缩**；
- 上游 `qwen4_detector.py` 会把整个 `<tool_call>...</tool_call>` 整块攒完才吐出，写代码时造成 **1.6 秒至 14 秒流式假死**；
- SGLang 默认 `/health` 每 30 秒偷偷触发一次 **1-token GPU Prefill + `sleep(1)`**！

**本仓库将这 12 项实战工程经验彻底固化为一套可复现、自带单元测试、采用 Apache-2.0 协议的开源一键部署套件。**

---

## ✨ 核心特性

- **零量化满血 BF16 技术栈**：100% BF16 模型权重 + BF16 KV 缓存 + BF16 Mamba 状态 + BF16 DFlash2 草稿缓存；利用锁页主机内存进行逐层嵌入卸载（`--ple-offload-embedding --ple-offload-backend pinned` + `SGLANG_ENABLE_QWEN4_PLE_FUSION=1`）。
- **真正逐 Token 增量式工具调用流式补丁（`patches/patch_qwen4_detector.py`）**：用模式感知的状态机替换上游整块缓冲解析器，毫秒级吐出函数名，并对 `content`、`code`、`command`、`patch` 等长字符串参数逐字增量流式输出（`1,585ms` 假死 → **`29–60ms` 流畅分片**，JSON 拼接结果与上游 100% 逐字节一致）。
- **V3.2 纯 ASGI 双协议代理网关（`proxy/qwen4_proxy_v3.py`）**：
  - 支持双鉴权（`Authorization: Bearer` 与 `x-api-key`），原生打通 **OpenAI**（`/v1/chat/completions`、`/v1/responses`）与 **Anthropic**（`/v1/messages`）。
  - 自动清洗 Qwen4 SGLang 的全部 **5 类 `400` 报错雷区**（`reasoning_effort`、顶层 `thinking`、冲突的 `enable_thinking`、非 JSON 工具历史参数、`max_tokens` 越界自动裁剪并透明重试）。
  - 自动剥离 Claude Code 易变的 `x-anthropic-billing-header` 系统块 → **97%–99.9% Radix + Mamba 前缀缓存命中率**。
  - 全流式接口内置 15 秒 `: keepalive\n\n` SSE 心跳 + `Cache-Control: no-cache, no-transform`（彻底根治 Cloudflare 524），并支持客户端 `Content-Encoding: gzip` 请求体透明解压加速跨洲上传。
  - 客户端断连瞬间主动中止上游连接（零僵尸 GPU 任务），并内置滚动末次请求零开销重放保活端点。
- **纯被动崩溃重启看门狗（`watchdog/service_watchdog_qwen4.py`）**：每 30 秒仅探测零 GPU 消耗的 `/v1/models`，绝不伪造任何合成负载，仅在进程异常退出时自动拉起。
- **8 项自动化端到端验收脚本（`scripts/verify_qwen4_e2e.py`）**：覆盖鉴权、流式吞吐、增量工具分片、Anthropic 计费头剥离缓存、5 类 `400` 防护、GZIP 上传及防误拒测试。

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    C["AI 编程 Agent 与 SDK\n(Claude Code / OpenAI / Anthropic / CLIProxyAPI)"]
    CF["Cloudflare 隧道 (HTTP/2)\nQuick / Named / 直连"]
    P["V3.2 纯 ASGI 代理 (:8000)\n• 双鉴权 & GZIP 透明解压\n• 计费头剥离 & 5类 400 清洗\n• 15s SSE 心跳 & 断连即时中止"]
    S["SGLang 推理引擎 (:8099)\n• 满血 BF16 Qwen4-35B-A3B + Pinned PLE\n• DFlash2 投机解码 (block=8)\n• 增量流式补丁 qwen4_detector.py\n• 746K–823K 纯 BF16 KV + Mamba Radix"]
    W["纯被动看门狗 (30s)\n• 探测 /v1/models (零 GPU)\n• 仅在崩溃时自动拉起"]

    C -- "HTTPS + SSE / GZIP" --> CF
    CF --> P
    P -- "HTTP/1.1 Loopback" --> S
    W -. "被动健康探测" .-> P
    W -. "被动健康探测" .-> S
```

---

## 📊 实测性能与基准数据

实测环境：单卡 **NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB 显存，`sm_120`，PCIe Gen5 x16，驱动 `580.82.07`，CUDA `13.0`，176 GiB 主机内存）**，模型 `yanauto/Qwen4-35B-A3B-Heretic` (BF16) + `RadixArk/Qwen4-35B-A3B-Dflash2` (BF16)：

| 指标 | SGLang 默认配置 | 本套件推荐配置 (`--mem-fraction-static 0.935`) | 极限上下文模式 (`0.955`) |
| :--- | :---: | :---: | :---: |
| **权重 / KV / Mamba 精度** | BF16 | **100% 纯 BF16（零量化）** | **100% 纯 BF16（零量化）** |
| **纯 BF16 KV 上下文池** | `361,920` tokens | **`745,536` tokens（~746K）** | **`822,720` tokens（~823K）** |
| **初始化后显存安全余量** | ~3.0 GB | **`5.06 GB`（推荐）** | `3.18 GB` |
| **峰值解码速度（DFlash2）** | ~318 tok/s | **`382+ tok/s`**（`accept len = 5.53`） | `300–373 tok/s` |
| **超长上下文解码（90K–166K）** | — | **`130–265 tok/s`**（`accept len 2.0–3.5`） | `120–265 tok/s` |
| **冷 Prefill 耗时（41K–55K）** | ~2.0 s | **`1.5–2.0 s`**（~24K–35K tok/s） | `1.5–2.0 s` |
| **Radix 前缀缓存命中（Claude Code）** | `0%`（被计费头破坏） | **`97.1% – 99.9%`**（166K+ 实测） | `97.1% – 99.9%` |
| **工具调用流式体验（50 行代码）** | `1` 分片 / **`1,585ms` 假死** | **`230–243` 分片 / `60ms` 最大间隔**（OAI）<br>**`138` 分片 / `29ms` 最大间隔**（Anthropic） | 同左 |
| **250 KB 跨洲请求体上传首字** | `4,722 ms`（原始 JSON） | **`3,064 ms` 冷算 / `1,647 ms` 缓存命中**（GZIP） | 同左 |
| **分词器速度（82.6K Tokens）** | `13.0 ms`（`6.39M tok/s`） | `13.0 ms`（`6.39M tok/s`） | `13.0 ms` |

---

## 🚀 一键快速部署

### 硬件与环境要求
- **GPU**：NVIDIA RTX PRO 6000 96GB（Blackwell `sm_120`）—— 或任意 ≥96 GB 显存、CUDA 13.0+ 的 Linux GPU（如 H200 / B200 / 裸金属 / Docker / Colab G4）。
- **主机内存**：≥ 64 GiB 可用内存（用于锁页 PLE 卸载，推荐 128+ GiB）。
- **磁盘空间**：≥ 110 GB 可用空间（存放 BF16 主模型 + DFlash2 草稿模型 + JIT 编译缓存）。
- **操作系统与驱动**：Ubuntu 22.04/24.04 (Linux x86_64)，NVIDIA 驱动 ≥ 580 (CUDA 13.0+)。

### 1. 零配置一键拉起（自动生成强 API Key + Cloudflare Quick 隧道）

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

> **耗时说明**：HF Xet 并行拉取权重（~6 分钟）+ 隔离 `uv` 虚拟环境安装 + 首次 Blackwell `sm_120` JIT 编译（~5–8 分钟；后续重启仅需 ~2.5 分钟）。就绪后自动执行全部 **8 项端到端验收** 并打印 `DEPLOY_SUCCESS!` 及调用地址与密钥（保存在 `$WORK_DIR/qwen4_endpoint.json`）。

### 2. 可选部署模式（永久域名 / 直连无隧道 / 切换 823K 极限上下文）

```bash
# 永久域名（Cloudflare Named Tunnel）
CF_TUNNEL_MODE=named \
CF_TUNNEL_TOKEN="<你的_CLOUDFLARE_TUNNEL_TOKEN>" \
PERMANENT_URL="https://qwen4.yourdomain.com" \
API_KEY="sk-qwen4-your-strong-secret" \
bash scripts/deploy_qwen4_pro6000.sh

# 无隧道直连（本机已有公网 IP 或反向代理）
CF_TUNNEL_MODE=none PROXY_HOST=0.0.0.0 PROXY_PORT=8000 bash scripts/deploy_qwen4_pro6000.sh

# 极限 823K 纯 BF16 上下文模式
MEM_FRACTION_STATIC=0.955 bash scripts/deploy_qwen4_pro6000.sh
```

### 3. 单独打“工具调用增量流式补丁”（适合已有 SGLang 环境的用户）

```bash
python patches/patch_qwen4_detector.py            # 自动定位并打补丁 + 运行 20 组等价性自检
python patches/patch_qwen4_detector.py --revert   # 一键无损还原 .orig 原文件
```

---

## 🧩 12 个真实 Blackwell & SGLang 踩坑与解决方案

以下全部故障均在真实 RTX PRO 6000 环境中遭遇并彻底闭环，完整日志、堆栈与原理剖析请参阅 **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)**：

| 序号 | 实际踩坑现象 | 根因定位 | 本套件内置解决方案 |
| :-: | :--- | :--- | :--- |
| **1** | CUDA 13.2 导致驱动 580 崩溃 | PyPI 默认拉取 `cuda-toolkit 13.2` / `cu132` | 显式锁死 `--extra-index-url .../cu130` 与 `torch==2.14.1+cu130` |
| **2** | `tilelang` 与 `tvm-ffi` / `numpy 2.5` 依赖撕裂 | 各预编译轮子版本边界冲突 | 实测黄金矩阵：`flashinfer-python==0.7.6.post1`、`tilelang==0.1.16`、`apache-tvm-ffi==0.1.12`、`numpy<2.5` |
| **3** | Rust `TreeCoreInitParamsBinding` 符号崩溃 | 覆盖 Qwen4 源码后 `.so` ABI 不匹配 | 备份还原 `.so` + `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python` |
| **4** | 首次 `sm_120` JIT 编译超时（`cub_topk.cu`） | Blackwell CUBIN 首次编译需 5–10 分钟 | 900s 等待窗口 + 可选 `RUN_DRYRUN_WARMUP=1`（`--load-format dummy` 预编译） |
| **5** | 96 GB 显存上下文被锁死在 `361K` | 默认 Mamba 槽位与 Prefill CUDA Graph 狂吞显存 | `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` → **`746K–823K` BF16** |
| **6** | `--speculative-dflash-draft-kv-ring` 报错 | 仅是内部 `ServerArgs` 字段，并非 CLI 参数 | 正确 DFlash2 启动参数组（`--speculative-dflash-block-size 8 --speculative-use-block-verification`） |
| **7** | Claude Code / Agent 陷入无限循环压缩（`400`） | `encoding_qwen4.py` 存在 5 类严格参数拒收雷区 | V3.2 代理自动清洗 `reasoning_effort`、顶层 `thinking`、工具历史 JSON 及 `max_tokens` 裁剪重试 |
| **8** | Claude Code 前缀缓存命中率 `0%` | 易变的 `x-anthropic-billing-header` 破坏前缀哈希 | V3.2 代理转发前自动剥离计费头 → **`97%–99.9%` Radix 命中** |
| **9** | 工具调用流式输出卡顿假死 `1.6s–14s` | 上游 `qwen4_detector.py` 缓存完整 `<tool_call>` 块 | `patches/patch_qwen4_detector.py` → **`29–60ms` 逐字实时流式** |
| **10** | 每 30 秒后台偷偷执行 1-token GPU Prefill | SGLang `/health` 默认执行 `/health_generate` + `sleep(1)` | 设置 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` 且只探测 `/v1/models` |
| **11** | 31 次 Triton `fused_moe_kernel` 显存不足告警 | `0.955` 仅剩 `0.73 GiB` 可用显存 | 默认 `--mem-fraction-static 0.935`（`5.06 GB` 安全余量）+ `--chunked-prefill-size 16384` |
| **12** | Cloudflare IPv6 `SSLEOFError` 与大包上传慢 | 双栈 IPv6 TLS 断流 + 未压缩 250KB JSON 跨洲传输 | V3.2 支持请求体 `gzip` 透明解压 + `no-transform` 响应头 + IPv4 路由建议 |

---

## 🔌 客户端接入（Claude Code / OpenAI / Anthropic）

### Claude Code（[`examples/claude_code_env.sh`](../../examples/claude_code_env.sh)）
```bash
export ANTHROPIC_BASE_URL="https://YOUR_ENDPOINT_DOMAIN"
export ANTHROPIC_AUTH_TOKEN="sk-qwen4-YOUR_API_KEY"
export ANTHROPIC_MODEL="qwen4-35b-a3b-heretic"
export CLAUDE_CODE_AUTO_COMPACT_WINDOW="670000"
export CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="90"
export API_TIMEOUT_MS="600000"
claude
```

- Python OpenAI / Anthropic SDK 流式示例：[`examples/sdk_examples.py`](../../examples/sdk_examples.py)
- CC-Switch 一键配置模板：[`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json)
- CLIProxyAPI 配置片段（含绕过 IPv6 闪断建议）：[`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml)

---

## 🧪 离线单元测试与在线验收

```bash
# 无需 GPU，Windows / macOS / Linux 均可直接运行离线单元测试
python -m unittest discover -s tests -v

# 对运行中的服务执行全部 8 项端到端实测验收
python scripts/verify_qwen4_e2e.py --url https://YOUR_ENDPOINT_DOMAIN --key sk-qwen4-YOUR_API_KEY
```

---

## 📚 参考引用与知识产权声明

### 上游模型、引擎与官方文档
- **Qwen 模型家族**：[QwenLM GitHub](https://github.com/QwenLM) · [Qwen 官方博客](https://qwenlm.github.io/)
- **BF16 社区无审查版权重**：[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)
- **DFlash2 投机解码草稿模型**：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **SGLang 推理引擎与 RadixAttention**：[sgl-project/sglang](https://github.com/sgl-project/sglang) · Zheng et al. ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104))
- **FlashInfer**：[flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) · Ye et al. ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005))
- **XGrammar**：[mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar) · Dong et al. ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100))
- **Cloudflare Tunnel**：[Cloudflare Zero Trust 官方文档](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/)
- **uv 包管理器**：[astral-sh/uv](https://github.com/astral-sh/uv)
- **接口规范**：[OpenAI API 文档](https://platform.openai.com/docs/api-reference) · [Anthropic Messages API 文档](https://docs.anthropic.com/en/api/messages)

### 开源许可与知识产权说明
- **代码与文档许可**：本仓库全部原创部署脚本、代理中间件、流式补丁、测试与文档均采用 **[Apache License 2.0](../../LICENSE)** 协议开源（含专利授权条款）。
- **模型权重声明**：本仓库**不托管也不再分发任何模型权重文件**，所有权重均在运行时由用户直接从 Hugging Face 拉取并遵循其各自上游许可协议。
- **第三方致谢与商标声明**：完整归属与商标免责说明请参阅 **[`NOTICE`](../../NOTICE)**，引用信息请参阅 **[`CITATION.cff`](../../CITATION.cff)**。本项目为独立社区工程实践，与上述各商标权利人无隶属或背书关系。
