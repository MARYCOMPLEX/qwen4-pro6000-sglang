---
name: Bug Report
about: Report a deployment, SGLang, proxy, or streaming issue
title: "[Bug]: "
labels: bug
---

### Hardware & Environment
- GPU model & VRAM (output of `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv`):
- OS / Container (Bare-metal Linux / Docker / Colab / RunPod / Vast.ai):
- CUDA & Python version:

### Reproduction Steps
1. Command / env vars used:
2. Client used (Claude Code / OpenAI SDK / Anthropic SDK / OpenCode / etc.):

### Logs / Error Output
Please attach relevant lines from `logs/sglang.log` and `logs/proxy_errors.log` (redact any API keys or tunnel tokens!).
