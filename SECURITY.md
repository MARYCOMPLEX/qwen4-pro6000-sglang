# Security Policy

## Reporting a Vulnerability
If you discover a security vulnerability in the proxy authentication layer, request sanitization, or deployment scripts, please open a private GitHub Security Advisory on this repository rather than disclosing exploit details publicly.

## Secret Hygiene Best Practices
- `scripts/deploy_qwen4_pro6000.sh` writes runtime secrets (`qwen4_endpoint.json`, `.cf_tunnel_token`) with `chmod 600` inside `WORK_DIR` and excludes them via `.gitignore`.
- Never hardcode `API_KEY` or `CF_TUNNEL_TOKEN` into committed files or shell history when sharing logs.
- The V3.2 proxy binds to `127.0.0.1:8000` by default and exposes public access only through Cloudflare Tunnel (or explicit `PROXY_HOST=0.0.0.0` opt-in).
- The passive watchdog (`watchdog/service_watchdog_qwen4.py`) never generates synthetic GPU traffic and only checks local loopback health.
