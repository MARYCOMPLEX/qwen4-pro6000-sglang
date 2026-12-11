#!/usr/bin/env python3
# Copyright 2026 qwen4-pro6000-sglang contributors
# Licensed under the Apache License, Version 2.0
"""Passive Crash-Only 30-Second Watchdog for the Qwen4 SGLang Serving Stack.

Strictly passive:
  - NEVER submits synthetic inference requests or fake GPU load.
  - Probes lightweight `/v1/models` (zero GPU work) instead of SGLang `/health_generate`.
  - Automatically restarts SGLang (`:8099`) or the optional local proxy (`:8000`) only on crash.
"""

import os
import subprocess
import time
import urllib.request

WORK = os.environ.get("QWEN4_WORK_DIR", "/content/qwen4_deploy")
LOG_PATH = os.path.join(WORK, "logs", "watchdog.log")
CHECK_INTERVAL = int(os.environ.get("QWEN4_WATCHDOG_INTERVAL", "30"))
ENABLE_PROXY = os.environ.get("QWEN4_ENABLE_PROXY", "1").strip() == "1"
SGLANG_PORT = int(os.environ.get("SGLANG_PORT", "8099"))
PROXY_PORT = int(os.environ.get("PROXY_PORT", "8000"))


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


def pgrep(pat: str) -> bool:
    r = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
    return bool(r.stdout.strip())


def http_ok(url: str, timeout: float = 4.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def start_detached(cmd: list[str], log_file: str) -> None:
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as lf:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )


def main() -> None:
    log(f"Passive crash-only watchdog started (work={WORK}, interval={CHECK_INTERVAL}s, proxy={ENABLE_PROXY})")
    while True:
        time.sleep(CHECK_INTERVAL)
        try:
            # 1. Check SGLang backend
            if not pgrep("[s]glang.launch_server"):
                sgl_sh = os.path.join(WORK, "start_sglang.sh")
                if os.path.exists(sgl_sh):
                    log("ALERT: sglang.launch_server process missing -> restarting start_sglang.sh")
                    start_detached(["bash", sgl_sh], os.path.join(WORK, "logs", "sglang.log"))
                    time.sleep(30)

            # 2. Check optional local compatibility proxy using zero-GPU /v1/models check
            if ENABLE_PROXY:
                proxy_proc = pgrep("[q]wen4_proxy_v3.py")
                proxy_sh = os.path.join(WORK, "start_proxy.sh")
                if not proxy_proc and os.path.exists(proxy_sh):
                    log("ALERT: qwen4_proxy_v3.py missing -> restarting start_proxy.sh")
                    start_detached(["bash", proxy_sh], os.path.join(WORK, "logs", "proxy.log"))
                elif (
                    proxy_proc
                    and not http_ok(f"http://127.0.0.1:{PROXY_PORT}/health", 4.0)
                    and http_ok(f"http://127.0.0.1:{SGLANG_PORT}/v1/models", 3.0)
                ):
                    log("ALERT: proxy unhealthy while SGLang healthy -> restarting proxy")
                    subprocess.run(["pkill", "-f", "[q]wen4_proxy_v3.py"], check=False)
                    time.sleep(1)
                    start_detached(["bash", proxy_sh], os.path.join(WORK, "logs", "proxy.log"))
        except Exception as e:
            log(f"Watchdog loop error: {e}")


if __name__ == "__main__":
    main()
