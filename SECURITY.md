# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability in the proxy authentication layer, request sanitization, or deployment scripts, please open a private GitHub Security Advisory on this repository rather than disclosing exploit details publicly.

## Secret Hygiene Best Practices
- `scripts/deploy_qwen4_pro6000.sh` writes runtime metadata (`qwen4_endpoint.json`) with `chmod 600` inside `WORK_DIR` and excludes it via `.gitignore`.
- Never hardcode `API_KEY` or `HF_TOKEN` into committed files or shell history when sharing logs.
- Both SGLang (`:8099`) and the optional local compatibility layer (`:8000`) bind to `127.0.0.1` by default unless you explicitly opt in via `PROXY_HOST=0.0.0.0` or `SGLANG_HOST=0.0.0.0`.
- The passive watchdog (`watchdog/service_watchdog_qwen4.py`) never generates synthetic GPU traffic and only checks local loopback health.
