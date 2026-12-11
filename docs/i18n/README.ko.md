<div align="center">

# ⚡ Qwen4-35B-A3B 풀 BF16 + DFlash2 모델 원클릭 배포 키트 (RTX PRO 6000 96GB / SGLang)

**단일 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 모델 서빙 자체에 집중한 원클릭 배포 키트 — 무양자화 100% BF16 `382+ tok/s` 디코딩, `746K–823K` 컨텍스트, 증분형 툴 콜 스트리밍 패치, 선택형 로컬 OpenAI/Anthropic 호환 레이어 및 12가지 실전 문제 해결 수록.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#벤치마크-및-배포-성능)

<p align="center">
  <b>🌍 언어:</b>
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.zh-TW.md">繁體中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <b>한국어</b> ·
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

## 🌟 프로젝트 범위

특정 외부 네트워크/터널 구성에 종속되지 않고 **단일 RTX PRO 6000 96GB (`sm_120`)에서 풀 BF16 `Qwen4-35B-A3B` + `DFlash2`를 최고 성능으로 배포하는 것**에 집중합니다. 로컬 호환 레이어(`:8000`) 또는 순수 SGLang(`:8099`, `ENABLE_PROXY=0`)을 실행한 뒤 원하는 환경에 자유롭게 연결하세요.

## 📊 벤치마크 및 배포 성능

| 항목 | SGLang 기본값 | 권장 설정 (`0.935`) | 최대 컨텍스트 (`0.955`) |
| :--- | :---: | :---: | :---: |
| **가중치 / KV / Mamba 정밀도** | BF16 | **100% 순수 BF16 (무양자화)** | **100% 순수 BF16 (무양자화)** |
| **순수 BF16 KV 풀** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **초기화 후 여유 VRAM** | ~3.0 GB | **`5.06 GB` (Triton 경고 0건)** | `3.18 GB` |
| **최고 디코딩 속도 (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **장문 디코딩 (90K–166K)** | — | **`130–265 tok/s`** | `120–265 tok/s` |
| **Radix 프리픽스 캐시 적중률** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **툴 콜 스트리밍 (50줄 코드)** | `1` 청크 / `1,585ms` 멈춤 | **`230–243` 청크 / `60ms`** (OAI)<br>**`138` 청크 / `29ms`** (Anthropic) | 동일 |
| **배포 및 재시작 소요 시간** | — | **최초 콜드 배포 ~12–15분** (병렬 다운로드 ~6분 + 최초 JIT ~5–8분)<br>**웜 재시작 ~2.5분** | 동일 |

## 🚀 빠른 시작

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
# 순수 SGLang(:8099)만 실행: ENABLE_PROXY=0 SGLANG_HOST=0.0.0.0 bash scripts/deploy_qwen4_pro6000.sh
# 기존 SGLang에 증분 툴 콜 패치만 적용: python patches/patch_qwen4_detector.py
```

## 🧩 해결된 12가지 Blackwell & SGLang 문제

상세 로그와 분석은 **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** 를 참고하세요 (CUDA 13.0 고정, `tilelang`/`flashinfer`/`numpy<2.5` 행렬, Rust Radix ABI, 초기 `sm_120` JIT, `361K→746K–823K` Mamba 튜닝, DFlash2 CLI 인자, 5종 `400` 정제, 과금 헤더 제거, 증분 툴 콜 패치, `/health` 숨은 GPU 추론 차단, Triton MoE VRAM 여유, `Using a slow tokenizer` 오탐 실측 `6.39M tok/s`).

## 🔌 클라이언트 예제 및 라이선스

[`examples/claude_code_env.sh`](../../examples/claude_code_env.sh) 및 [`examples/sdk_examples.py`](../../examples/sdk_examples.py) 참고. 업스트림: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [uv](https://github.com/astral-sh/uv). **[Apache License 2.0](../../LICENSE)** (가중치 미포함, **[`NOTICE`](../../NOTICE)** · **[`CITATION.cff`](../../CITATION.cff)**).
