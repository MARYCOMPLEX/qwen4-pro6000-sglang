<div align="center">

# ⚡ Qwen4-35B-A3B 풀 BF16 + DFlash2 원클릭 배포 키트 (RTX PRO 6000 96GB / SGLang)

**단일 NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`) 환경에서 양자화 없는 100% BF16으로 `382+ tok/s` 디코딩과 `746K–823K` 컨텍스트를 달성하는 프로덕션 배포 키트 — 증분형 툴 콜 스트리밍 패치, OpenAI/Anthropic 듀얼 ASGI 프록시, 12가지 실전 트러블슈팅 완벽 수록.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)
[![CI](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml/badge.svg)](https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang/actions/workflows/ci.yml)
[![GPU](https://img.shields.io/badge/GPU-RTX_PRO_6000_96GB_(sm__120)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-SGLang_+_FlashInfer_+_DFlash2-orange)](https://github.com/sgl-project/sglang)
[![Context](https://img.shields.io/badge/Pure_BF16_KV-746K–823K_Tokens-purple)](../TROUBLESHOOTING_AND_PITFALLS.md#5-default-context-stuck-at-361k-instead-of-746k823k-pure-bf16)
[![Speed](https://img.shields.io/badge/Peak_Decode-382+_tok%2Fs-brightgreen)](#벤치마크-실측-데이터)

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

[빠른 시작](#빠른-시작) ·
[벤치마크](#벤치마크-실측-데이터) ·
[해결된 12가지 함정](#해결된-12가지-blackwell--sglang-실전-문제) ·
[클라이언트 연동](#클라이언트-연동-claude-code--openai--anthropic) ·
[참고자료 및 지식재산권](#참고자료-인용-및-지식재산권)

</div>

---

## 🌟 프로젝트 소개

단일 **NVIDIA RTX PRO 6000 Blackwell 96GB (`sm_120`)** 에서 **100% 풀 BF16 `Qwen4-35B-A3B`**([`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) 등)와 **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** 추측 디코딩을 함께 구동하면 양자화 손실 없이 **`382+ tok/s`** 속도와 **`746K–823K`** 초장문 컨텍스트를 확보할 수 있습니다.

그러나 기본 설정 그대로 배포하면 CUDA 13.2/드라이버 580 충돌, `tilelang`/`flashinfer` 의존성 꼬임, Rust Radix ABI 크래시, `361K` 컨텍스트 제한, Claude Code 무한 압축 루프(5종의 `400` 오류 + 과금 헤더 캐시 파괴), 툴 콜 스트리밍 **1.6~14초 멈춤**, `/health` 의 30초마다 숨은 GPU 추론 등 **12가지 치명적인 문제**에 부딪힙니다. 본 저장소는 이를 모두 자동 해결한 Apache-2.0 프로덕션 키트입니다.

## ✨ 핵심 기능

- **무양자화 풀 BF16 스택**: 가중치·KV 캐시·Mamba 상태·DFlash2 전부 BF16 유지, 고정 호스트 RAM으로 Per-Layer Embedding 오프로드.
- **실시간 토큰 단위 증분 툴 콜 스트리밍 패치([`patches/patch_qwen4_detector.py`](../../patches/patch_qwen4_detector.py))**: 기존 `qwen4_detector.py`의 블록 전체 버퍼링을 제거하여 `1,585ms` 멈춤을 **`29–60ms` 실시간 청크**로 단축 (JSON 100% 비트 일치).
- **V3.2 순수 ASGI 듀얼 프로토콜 프록시([`proxy/qwen4_proxy_v3.py`](../../proxy/qwen4_proxy_v3.py))**: OpenAI/Anthropic 양방향 인증, 5종 `400` 오류 자동 정제 및 재시도, `x-anthropic-billing-header` 제거(**97%–99.9% Radix 프리픽스 캐시 적중**), 15초 SSE 하트비트(Cloudflare 524 방지), `gzip` 요청 본문 자동 압축 해제, 클라이언트 연결 종료 시 즉시 업스트림 중단.
- **완전 수동형 크래시 감시 워치독([`watchdog/service_watchdog_qwen4.py`](../../watchdog/service_watchdog_qwen4.py))** 및 **8항목 자동 E2E 검증([`scripts/verify_qwen4_e2e.py`](../../scripts/verify_qwen4_e2e.py))**.

## 📊 벤치마크 실측 데이터

| 항목 | SGLang 기본값 | 본 키트 권장 (`0.935`) | 최대 컨텍스트 (`0.955`) |
| :--- | :---: | :---: | :---: |
| **가중치 / KV / Mamba 정밀도** | BF16 | **100% 순수 BF16 (무양자화)** | **100% 순수 BF16 (무양자화)** |
| **순수 BF16 KV 풀** | `361,920` tokens | **`745,536` tokens (~746K)** | **`822,720` tokens (~823K)** |
| **최고 디코딩 속도 (DFlash2)** | ~318 tok/s | **`382+ tok/s`** (`accept len = 5.53`) | `300–373 tok/s` |
| **Radix 캐시 적중률 (Claude Code)** | `0%` | **`97.1% – 99.9%`** | `97.1% – 99.9%` |
| **툴 콜 스트리밍 (50줄 코드)** | `1` 청크 / `1,585ms` 멈춤 | **`230–243` 청크 / `60ms`** (OAI)<br>**`138` 청크 / `29ms`** (Anthropic) | 동일 |
| **250 KB 대륙간 업로드 TTFT** | `4,722 ms` | **`3,064 ms` 콜드 / `1,647 ms` 적중** (GZIP) | 동일 |

## 🚀 빠른 시작

```bash
git clone https://github.com/MARYCOMPLEX/qwen4-pro6000-sglang.git
cd qwen4-pro6000-sglang
bash scripts/deploy_qwen4_pro6000.sh
```

기존 SGLang 환경에 증분 툴 콜 패치만 적용:
```bash
python patches/patch_qwen4_detector.py          # 패치 적용 + 20개 자동 테스트
python patches/patch_qwen4_detector.py --revert # 원본 백업 복원
```

## 🧩 해결된 12가지 Blackwell & SGLang 실전 문제

전체 오류 로그와 원인 분석은 **[`docs/TROUBLESHOOTING_AND_PITFALLS.md`](../TROUBLESHOOTING_AND_PITFALLS.md)** 를 참고하세요:
1. **CUDA 13.2가 Driver 580과 충돌** → `cu130` 인덱스 및 `torch==2.14.1+cu130` 고정.
2. **`tilelang` / `flashinfer` / `numpy 2.5` 충돌** → 검증된 패키지 버전 행렬 고정.
3. **Rust `TreeCoreInitParamsBinding` ABI 크래시** → `.so` 복원 및 `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`.
4. **초기 `sm_120` JIT 타임아웃** → 900초 워밍업 창 및 `--load-format dummy` 사전 컴파일 지원.
5. **96 GB GPU에서 `361K` 컨텍스트 제한** → `--max-mamba-cache-size 16 --max-running-requests 3 --disable-prefill-cuda-graph` 로 **`746K–823K`** 확보.
6. **`--speculative-dflash-draft-kv-ring` CLI 오류** → 검증된 DFlash2 인자 세트 사용.
7. **에이전트 무한 압축 루프 (5종 `400` 오류)** → V3.2 프록시 자동 정제 및 재시도.
8. **Claude Code 프리픽스 캐시 `0%`** → `x-anthropic-billing-header` 자동 제거.
9. **툴 콜 `1.6s–14s` 스트리밍 멈춤** → 증분 패치로 `29–60ms` 실현.
10. **`/health`의 30초마다 숨은 GPU 추론** → `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` + `/v1/models` 프로브.
11. **Triton MoE 저VRAM 경고** → 기본 `0.935` (`5.06 GB` 여유) + `--chunked-prefill-size 16384`.
12. **Cloudflare IPv6 `SSLEOFError` 및 업로드 지연** → V3.2 GZIP 자동 해제, `no-transform` 헤더, IPv4 라우팅 안내.

## 🔌 클라이언트 연동 (Claude Code / OpenAI / Anthropic)

[`examples/claude_code_env.sh`](../../examples/claude_code_env.sh), [`examples/sdk_examples.py`](../../examples/sdk_examples.py), [`examples/cc_switch_provider.json`](../../examples/cc_switch_provider.json), [`examples/cliproxyapi_vllm_snippet.yaml`](../../examples/cliproxyapi_vllm_snippet.yaml) 예제를 참조하세요.

## 📚 참고자료, 인용 및 지식재산권

- 업스트림 리소스: [QwenLM](https://github.com/QwenLM) · [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) · [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang](https://github.com/sgl-project/sglang) ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)) · [XGrammar](https://github.com/mlc-ai/xgrammar) ([arXiv:2411.15100](https://arxiv.org/abs/2411.15100)) · [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) · [uv](https://github.com/astral-sh/uv).
- 라이선스 및 IP 고지: 모든 오리지널 코드와 문서는 **[Apache License 2.0](../../LICENSE)** 으로 배포되며, 본 저장소는 **모델 가중치를 호스팅하거나 재배포하지 않습니다**. 상세한 출처 및 상표권 고지는 **[`NOTICE`](../../NOTICE)** 및 **[`CITATION.cff`](../../CITATION.cff)** 를 확인하세요.
