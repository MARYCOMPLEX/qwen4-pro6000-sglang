# Copyright 2026 qwen4-pro6000-sglang contributors
# Licensed under the Apache License, Version 2.0
"""Pure-ASGI V3.2 Dual-Auth Proxy for Qwen4-35B-A3B on SGLang.

Features:
  - Dual authentication: OpenAI `Authorization: Bearer <key>` & Anthropic `x-api-key: <key>`
  - OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) & Anthropic (`/v1/messages`)
  - Strips volatile Claude Code `x-anthropic-billing-header` system blocks (97%-99.9% Radix cache hit)
  - Auto-sanitizes 5 Qwen4 SGLang `400 Bad Request` triggers:
      1) Top-level `thinking` on `/v1/chat/completions` -> `chat_template_kwargs.enable_thinking`
      2) Unsupported `reasoning_effort` values (`medium`/`none`/`minimal`/`off`) -> Qwen4-valid values
      3) Conflicting `enable_thinking=False` + `reasoning_effort`
      4) Non-JSON strings in historical `tool_calls[].function.arguments` (`strict_arguments=True`)
      5) `input_tokens + max_tokens > max_req_len` overflow -> automatic clamp & transparent retry
  - 15s SSE `: keepalive\\n\\n` heartbeats + `Cache-Control: no-cache, no-transform` (prevents proxy/LB idle timeouts)
  - Transparent `Content-Encoding: gzip` request body decompression
  - Client-disconnect propagation (`_force_close_upstream`) to immediately abort orphaned GPU work
  - Zero-pollution rolling last-request replay keep-alive (`/v1/keepalive/status`, `/v1/keepalive/replay`)
  - Zero-GPU `/health` check (probes SGLang `/v1/models` instead of `/health_generate`)
"""

import asyncio
import copy
import datetime
import gzip
import json
import os
import re
import time
from typing import Any, Dict, Optional

import httpx
import uvicorn

UPSTREAM_BASE = os.environ.get("QWEN4_UPSTREAM_URL", "http://127.0.0.1:8099").rstrip("/")
API_KEY = os.environ.get("QWEN4_API_KEY", "").strip()
SERVED_MODEL = os.environ.get("QWEN4_MODEL_NAME", "qwen4-35b-a3b-heretic")
LISTEN_HOST = os.environ.get("QWEN4_PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("QWEN4_PROXY_PORT", "8000"))
SSE_KEEPALIVE_SEC = float(os.environ.get("QWEN4_SSE_KEEPALIVE_SEC", "15.0"))
MAX_CTX_TOKENS = int(os.environ.get("QWEN4_MAX_CTX_TOKENS", "745536"))
ERR_LOG_PATH = os.environ.get("QWEN4_ERR_LOG_PATH", "./logs/proxy_errors.log")

EXTRA_ALIASES = {
    x.strip()
    for x in os.environ.get("QWEN4_MODEL_ALIASES", "").split(",")
    if x.strip()
}

MODEL_ALIASES = {
    SERVED_MODEL,
    "qwen4-35b-a3b-heretic",
    "qwen4-35b-a3b-uncensored",
    "qwen4-35b-a3b",
    "Qwen4-35B-A3B-Heretic",
    "yanauto/Qwen4-35B-A3B-Heretic",
    *EXTRA_ALIASES,
}

EFFORT_MAP = {
    "xhigh": "xhigh",
    "high": "high",
    "medium": "high",
    "med": "high",
    "low": "low",
    "minimal": "off",
    "none": "off",
    "off": "off",
    "disabled": "off",
}

START_TIME = time.monotonic()

STATE: Dict[str, Any] = {
    "in_flight": 0,
    "saved_req": None,  # {"path": str, "body": dict, "chars": int, "ts": float}
    "last_real_req_ts": None,
    "last_replay_ts": None,
    "last_replay_result": None,
    "replay_ok_total": 0,
    "replay_fail_total": 0,
    "replay_skipped_busy_total": 0,
    "disconnected_cancels_total": 0,
    "auto_sanitized_total": 0,
    "auto_clamped_retry_total": 0,
    "recent_errors": [],
}

_client: Optional[httpx.AsyncClient] = None


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=8, keepalive_expiry=60.0)
        timeout = httpx.Timeout(connect=15.0, read=1800.0, write=120.0, pool=30.0)
        _client = httpx.AsyncClient(base_url=UPSTREAM_BASE, limits=limits, timeout=timeout, http2=False)
    return _client


def _log_upstream_error(path: str, status: int, err_txt: str, meta: dict) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    entry = {
        "ts": ts,
        "path": path,
        "status": status,
        "error": err_txt[:500],
        "meta": meta,
    }
    STATE["recent_errors"].append(entry)
    if len(STATE["recent_errors"]) > 10:
        STATE["recent_errors"] = STATE["recent_errors"][-10:]
    try:
        parent = os.path.dirname(os.path.abspath(ERR_LOG_PATH))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(ERR_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


async def _force_close_upstream(resp: Optional[httpx.Response], completed_ok: bool) -> None:
    if resp is None:
        return
    if not completed_ok:
        try:
            stream = getattr(resp, "stream", None)
            inner = getattr(stream, "_stream", None) or stream
            conn = getattr(inner, "_connection", None)
            net = getattr(conn, "_network_stream", None) if conn is not None else None
            if net is not None:
                try:
                    await asyncio.wait_for(net.aclose(), timeout=1.5)
                except Exception:
                    pass
                sock = getattr(net, "_stream", None)
                raw = getattr(sock, "_transport", None) if sock is not None else None
                if raw is not None:
                    try:
                        raw.abort()
                    except Exception:
                        pass
        except Exception:
            pass
    try:
        await asyncio.wait_for(resp.aclose(), timeout=1.5)
    except Exception:
        pass


def _check_auth(headers: Dict[bytes, bytes]) -> bool:
    if not API_KEY:
        return True
    auth = headers.get(b"authorization", b"").decode("latin-1", "ignore").strip()
    if auth.lower().startswith("bearer ") and auth[7:].strip() == API_KEY:
        return True
    xkey = headers.get(b"x-api-key", b"").decode("latin-1", "ignore").strip()
    if xkey == API_KEY:
        return True
    return False


def _sanitize_qwen4_payload(path: str, payload: dict) -> dict:
    changed = False

    # 1. Normalize model name aliases to served model name
    m = payload.get("model")
    if isinstance(m, str):
        m_clean = m.removesuffix("[1m]")
        if m in MODEL_ALIASES or m_clean in MODEL_ALIASES or m_clean.startswith(("qwen4", "claude-")):
            payload["model"] = SERVED_MODEL

    # 2. Strip volatile Claude Code x-anthropic-billing-header block from system to preserve 97%-99.9% Radix cache hit
    if path.startswith("/v1/messages") and "system" in payload:
        sys_val = payload["system"]
        if isinstance(sys_val, list):
            cleaned = []
            for blk in sys_val:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    txt = blk.get("text", "")
                    if isinstance(txt, str) and "x-anthropic-billing-header" in txt:
                        continue
                cleaned.append(blk)
            payload["system"] = cleaned
        elif isinstance(sys_val, str) and "x-anthropic-billing-header" in sys_val:
            lines = [ln for ln in sys_val.splitlines() if "x-anthropic-billing-header" not in ln]
            payload["system"] = "\n".join(lines)

    # 3. Normalize Qwen4 thinking & reasoning_effort to prevent SGLang 400 BadRequest and ignored template args
    ctk = payload.get("chat_template_kwargs")
    if not isinstance(ctk, dict):
        ctk = None

    def _ensure_ctk() -> dict:
        nonlocal ctk
        if ctk is None:
            ctk = {}
            payload["chat_template_kwargs"] = ctk
        return ctk

    if ctk is not None:
        if "thinking" in ctk:
            tval = ctk.pop("thinking")
            if isinstance(tval, bool) and "enable_thinking" not in ctk:
                ctk["enable_thinking"] = tval
            changed = True
        if "reasoning_effort" in ctk and isinstance(ctk["reasoning_effort"], str):
            mapped = EFFORT_MAP.get(ctk["reasoning_effort"].strip().lower())
            if mapped == "off":
                ctk.pop("reasoning_effort", None)
                ctk["enable_thinking"] = False
                changed = True
            elif mapped and mapped != ctk["reasoning_effort"]:
                ctk["reasoning_effort"] = mapped
                changed = True

    # Normalize top-level `thinking` on OpenAI /v1/chat/completions (Anthropic /v1/messages handles it natively)
    if path == "/v1/chat/completions" and "thinking" in payload:
        top_th = payload.pop("thinking")
        if isinstance(top_th, bool):
            _ensure_ctk()["enable_thinking"] = top_th
            if not top_th:
                payload.pop("reasoning_effort", None)
                _ensure_ctk().pop("reasoning_effort", None)
            changed = True
        elif isinstance(top_th, dict):
            ttype = str(top_th.get("type") or "").strip().lower()
            if ttype in ("disabled", "off", "none", "false"):
                _ensure_ctk()["enable_thinking"] = False
                payload.pop("reasoning_effort", None)
                _ensure_ctk().pop("reasoning_effort", None)
                changed = True
            elif ttype in ("enabled", "on", "adaptive", "true"):
                _ensure_ctk()["enable_thinking"] = True
                changed = True
        elif isinstance(top_th, str):
            tl = top_th.strip().lower()
            if tl in ("disabled", "off", "none", "false"):
                _ensure_ctk()["enable_thinking"] = False
                payload.pop("reasoning_effort", None)
                _ensure_ctk().pop("reasoning_effort", None)
                changed = True
            elif tl in ("enabled", "on", "true"):
                _ensure_ctk()["enable_thinking"] = True
                changed = True

    top_eff = payload.get("reasoning_effort")
    if isinstance(top_eff, str):
        mapped = EFFORT_MAP.get(top_eff.strip().lower())
        if mapped == "off":
            payload.pop("reasoning_effort", None)
            _ensure_ctk()["enable_thinking"] = False
            changed = True
        elif mapped and mapped != top_eff:
            payload["reasoning_effort"] = mapped
            changed = True

    # Resolve conflict between enable_thinking and reasoning_effort
    if ctk is not None and "enable_thinking" in ctk:
        et = ctk.get("enable_thinking")
        eff = payload.get("reasoning_effort") or ctk.get("reasoning_effort")
        if et is False and eff is not None:
            payload.pop("reasoning_effort", None)
            ctk.pop("reasoning_effort", None)
            changed = True
        elif et is True and eff == "off":
            if "reasoning_effort" in payload:
                payload["reasoning_effort"] = "high"
            if "reasoning_effort" in ctk:
                ctk["reasoning_effort"] = "high"
            changed = True

    # 4. Sanitize assistant tool_calls[].function.arguments so strict_arguments=True never throws 400
    msgs = payload.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        args = fn.get("arguments")
                        if isinstance(args, str):
                            s = args.strip()
                            if s:
                                try:
                                    parsed_a = json.loads(s)
                                    if not isinstance(parsed_a, (dict, list)):
                                        fn["arguments"] = json.dumps({"value": parsed_a}, ensure_ascii=False)
                                        changed = True
                                except Exception:
                                    fn["arguments"] = json.dumps({"_raw": s}, ensure_ascii=False)
                                    changed = True

    if changed:
        STATE["auto_sanitized_total"] += 1
    return payload


def _try_extract_ctx_clamp(err_txt: str, payload: Optional[dict]) -> Optional[dict]:
    """If SGLang rejected solely because input_tokens + max_tokens > max_req_len, auto-clamp max_tokens."""
    if not isinstance(payload, dict):
        return None
    m = re.search(
        r"maximum context length is (\d+) tokens.*?(\d+) tokens from the input messages and (\d+) tokens for the completion",
        err_txt,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None
    max_len = int(m.group(1))
    inp_tok = int(m.group(2))
    avail = max_len - inp_tok - 64
    if avail < 64:
        return None
    cloned = copy.deepcopy(payload)
    if "max_completion_tokens" in cloned and cloned["max_completion_tokens"] is not None:
        cloned["max_completion_tokens"] = avail
    cloned["max_tokens"] = avail
    return cloned


def _maybe_save_rolling_request(path: str, payload: dict) -> None:
    if path not in ("/v1/chat/completions", "/v1/messages"):
        return
    try:
        raw_len = len(json.dumps(payload, ensure_ascii=False))
    except Exception:
        return
    if raw_len >= 200 or STATE["saved_req"] is None:
        STATE["saved_req"] = {
            "path": path,
            "body": copy.deepcopy(payload),
            "chars": raw_len,
            "ts": time.monotonic(),
        }


async def _send_json(send, status: int, obj: Any) -> None:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _read_body(receive) -> bytes:
    chunks = []
    while True:
        msg = await receive()
        mtype = msg.get("type")
        if mtype == "http.request":
            b = msg.get("body", b"")
            if b:
                chunks.append(b)
            if not msg.get("more_body", False):
                break
        elif mtype == "http.disconnect":
            break
    return b"".join(chunks)


def _status_payload() -> dict:
    now = time.monotonic()
    sr = STATE["saved_req"]
    return {
        "status": "ok",
        "shim_version": "V3.2",
        "backend": "sglang-qwen4-bf16",
        "model": SERVED_MODEL,
        "max_ctx_tokens": MAX_CTX_TOKENS,
        "uptime_sec": round(now - START_TIME, 1),
        "in_flight": STATE["in_flight"],
        "has_saved_req": sr is not None,
        "saved_prompt_chars": sr["chars"] if sr else 0,
        "saved_source": sr["path"] if sr else None,
        "last_real_req_age_sec": None if STATE["last_real_req_ts"] is None else round(now - STATE["last_real_req_ts"], 1),
        "last_replay_age_sec": None if STATE["last_replay_ts"] is None else round(now - STATE["last_replay_ts"], 1),
        "last_replay_result": STATE["last_replay_result"],
        "replay_ok_total": STATE["replay_ok_total"],
        "replay_fail_total": STATE["replay_fail_total"],
        "replay_skipped_busy_total": STATE["replay_skipped_busy_total"],
        "disconnected_cancels_total": STATE["disconnected_cancels_total"],
        "auto_sanitized_total": STATE["auto_sanitized_total"],
        "auto_clamped_retry_total": STATE["auto_clamped_retry_total"],
        "recent_errors": STATE["recent_errors"][-5:],
    }


async def _handle_keepalive_replay(send) -> None:
    if STATE["in_flight"] > 0:
        STATE["replay_skipped_busy_total"] += 1
        await _send_json(
            send,
            200,
            {
                "status": "skipped_busy",
                "mode": "skipped_busy",
                "in_flight": STATE["in_flight"],
                "has_saved_req": STATE["saved_req"] is not None,
                "disconnected_cancels_total": STATE["disconnected_cancels_total"],
                "replay_ok_total": STATE["replay_ok_total"],
            },
        )
        return

    sr = STATE["saved_req"]
    if sr is not None:
        target_path = sr["path"]
        replay_body = copy.deepcopy(sr["body"])
        replay_body["stream"] = False
        replay_body["max_tokens"] = 1
        if "max_completion_tokens" in replay_body:
            replay_body["max_completion_tokens"] = 1
        replay_body.pop("stream_options", None)
        mode = "replay_last_req"
    else:
        target_path = "/v1/chat/completions"
        replay_body = {
            "model": SERVED_MODEL,
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
        mode = "fallback_1tok"

    t0 = time.monotonic()
    STATE["in_flight"] += 1
    try:
        client = get_client()
        headers = {"content-type": "application/json"}
        if target_path == "/v1/messages":
            headers["anthropic-version"] = "2023-06-01"
        r = await client.post(target_path, json=replay_body, headers=headers, timeout=60.0)
        lat_ms = int((time.monotonic() - t0) * 1000)
        if r.status_code != 200:
            STATE["replay_fail_total"] += 1
            await _send_json(send, 502, {"status": "error", "http_status": r.status_code, "detail": r.text[:300]})
            return
        data = r.json()
        usage = data.get("usage") or {}
        if target_path == "/v1/messages":
            cached = int(usage.get("cache_read_input_tokens") or 0)
            inp = int(usage.get("input_tokens") or 0) + cached + int(usage.get("cache_creation_input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
        else:
            inp = int(usage.get("prompt_tokens") or 0)
            det = usage.get("prompt_tokens_details") or {}
            cached = int(det.get("cached_tokens") or usage.get("cached_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
        hit_pct = round((cached / inp) * 100.0, 1) if inp > 0 else 0.0
        now = time.monotonic()
        STATE["last_replay_ts"] = now
        STATE["replay_ok_total"] += 1
        res = {
            "status": "ok",
            "mode": mode,
            "latency_ms": lat_ms,
            "prompt_tokens": inp,
            "cached_tokens": cached,
            "cache_hit_pct": hit_pct,
            "completion_tokens": out_tok,
            "in_flight": max(0, STATE["in_flight"] - 1),
            "has_saved_req": sr is not None,
            "saved_prompt_chars": sr["chars"] if sr else 0,
            "last_real_req_age_sec": None if STATE["last_real_req_ts"] is None else round(now - STATE["last_real_req_ts"], 1),
            "disconnected_cancels_total": STATE["disconnected_cancels_total"],
            "replay_ok_total": STATE["replay_ok_total"],
        }
        STATE["last_replay_result"] = res
        await _send_json(send, 200, res)
    except Exception as e:
        STATE["replay_fail_total"] += 1
        await _send_json(send, 502, {"status": "error", "detail": str(e)[:300]})
    finally:
        STATE["in_flight"] = max(0, STATE["in_flight"] - 1)


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif msg["type"] == "lifespan.shutdown":
                if _client is not None and not _client.is_closed:
                    await _client.aclose()
                await send({"type": "lifespan.shutdown.complete"})
                return
        return

    if scope["type"] != "http":
        return

    method = scope["method"].upper()
    path = scope["path"]
    qs = scope.get("query_string", b"").decode("latin-1", "ignore")
    headers = {k.lower(): v for k, v in scope.get("headers", [])}

    # Lightweight /health: probe SGLang /v1/models (zero GPU work, avoids /health_generate)
    if path == "/health" and method == "GET":
        try:
            r = await get_client().get("/v1/models", timeout=5.0)
            if r.status_code == 200:
                await _send_json(
                    send,
                    200,
                    {"status": "ok", "model": SERVED_MODEL, "backend": "sglang", "max_ctx_tokens": MAX_CTX_TOKENS},
                )
                return
            await _send_json(send, 503, {"status": "backend_unhealthy", "code": r.status_code})
        except Exception as e:
            await _send_json(send, 503, {"status": "backend_down", "detail": str(e)[:200]})
        return

    if not _check_auth(headers):
        await _send_json(send, 401, {"error": {"message": "Invalid or missing API key", "type": "authentication_error"}})
        return

    if path == "/v1/keepalive/status" and method == "GET":
        await _send_json(send, 200, _status_payload())
        return
    if path == "/v1/keepalive/replay" and method == "POST":
        await _handle_keepalive_replay(send)
        return

    raw_body = await _read_body(receive) if method in ("POST", "PUT", "PATCH") else b""
    if raw_body and headers.get(b"content-encoding", b"").lower().strip() == b"gzip":
        try:
            raw_body = gzip.decompress(raw_body)
        except Exception:
            pass

    is_stream = False
    parsed_payload: Optional[dict] = None
    req_meta: dict = {"chars": len(raw_body)}
    is_inference = method == "POST" and path in (
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
    )

    if raw_body and b"application/json" in headers.get(b"content-type", b"").lower():
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
            if isinstance(parsed, dict):
                parsed = _sanitize_qwen4_payload(path, parsed)
                parsed_payload = parsed
                is_stream = bool(parsed.get("stream", False))
                req_meta = {
                    "keys": sorted(parsed.keys()),
                    "chars": len(raw_body),
                    "stream": is_stream,
                    "max_tokens": parsed.get("max_tokens"),
                    "max_completion_tokens": parsed.get("max_completion_tokens"),
                    "reasoning_effort": parsed.get("reasoning_effort"),
                    "thinking": parsed.get("thinking"),
                    "ctk": parsed.get("chat_template_kwargs"),
                    "msgs": len(parsed["messages"]) if isinstance(parsed.get("messages"), list) else None,
                    "tools": len(parsed["tools"]) if isinstance(parsed.get("tools"), list) else 0,
                }
                if is_inference:
                    _maybe_save_rolling_request(path, parsed)
                raw_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        except Exception:
            pass

    fwd_headers = {}
    for k, v in headers.items():
        ks = k.decode("latin-1")
        if ks in (
            "host",
            "content-length",
            "connection",
            "transfer-encoding",
            "authorization",
            "x-api-key",
            "accept-encoding",
            "content-encoding",
        ):
            continue
        fwd_headers[ks] = v.decode("latin-1")
    if raw_body:
        fwd_headers["content-type"] = "application/json"

    upstream_url = f"{path}?{qs}" if qs else path
    client = get_client()

    if is_inference:
        STATE["in_flight"] += 1
        STATE["last_real_req_ts"] = time.monotonic()

    disconnected = asyncio.Event()

    async def _watch_disconnect():
        while not disconnected.is_set():
            try:
                msg = await receive()
                if msg.get("type") == "http.disconnect":
                    disconnected.set()
                    return
            except Exception:
                disconnected.set()
                return

    watcher_task = asyncio.create_task(_watch_disconnect())
    resp: Optional[httpx.Response] = None
    completed_ok = False

    try:
        if is_stream:
            headers_sent = False

            async def _ensure_sse_headers():
                nonlocal headers_sent
                if not headers_sent:
                    headers_sent = True
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": [
                                (b"content-type", b"text/event-stream; charset=utf-8"),
                                (b"cache-control", b"no-cache, no-transform"),
                                (b"x-accel-buffering", b"no"),
                            ],
                        }
                    )

            req = client.build_request(method, upstream_url, headers=fwd_headers, content=raw_body)
            send_task = asyncio.create_task(client.send(req, stream=True))

            disc_fast = asyncio.create_task(disconnected.wait())
            await asyncio.wait({send_task, disc_fast}, timeout=2.0, return_when=asyncio.FIRST_COMPLETED)
            disc_fast.cancel()
            if disconnected.is_set() and not send_task.done():
                send_task.cancel()
                STATE["disconnected_cancels_total"] += 1
                return

            while not send_task.done():
                await _ensure_sse_headers()
                await send({"type": "http.response.body", "body": b": keepalive\n\n", "more_body": True})
                disc_task = asyncio.create_task(disconnected.wait())
                await asyncio.wait({send_task, disc_task}, timeout=SSE_KEEPALIVE_SEC, return_when=asyncio.FIRST_COMPLETED)
                disc_task.cancel()
                if disconnected.is_set() and not send_task.done():
                    send_task.cancel()
                    STATE["disconnected_cancels_total"] += 1
                    return

            resp = await send_task

            if resp.status_code == 400 and is_inference:
                err_bytes = await resp.aread()
                err_txt = err_bytes.decode("utf-8", "replace")
                clamped = _try_extract_ctx_clamp(err_txt, parsed_payload)
                if clamped is not None:
                    await _force_close_upstream(resp, True)
                    STATE["auto_clamped_retry_total"] += 1
                    retry_body = json.dumps(clamped, ensure_ascii=False).encode("utf-8")
                    req2 = client.build_request(method, upstream_url, headers=fwd_headers, content=retry_body)
                    send_task2 = asyncio.create_task(client.send(req2, stream=True))
                    while not send_task2.done():
                        await _ensure_sse_headers()
                        await send({"type": "http.response.body", "body": b": keepalive\n\n", "more_body": True})
                        disc_t2 = asyncio.create_task(disconnected.wait())
                        await asyncio.wait({send_task2, disc_t2}, timeout=SSE_KEEPALIVE_SEC, return_when=asyncio.FIRST_COMPLETED)
                        disc_t2.cancel()
                        if disconnected.is_set() and not send_task2.done():
                            send_task2.cancel()
                            STATE["disconnected_cancels_total"] += 1
                            return
                    resp = await send_task2
                else:
                    _log_upstream_error(path, resp.status_code, err_txt, req_meta)
                    if not headers_sent:
                        await send(
                            {
                                "type": "http.response.start",
                                "status": resp.status_code,
                                "headers": [
                                    (b"content-type", b"application/json; charset=utf-8"),
                                    (b"content-length", str(len(err_bytes)).encode("ascii")),
                                ],
                            }
                        )
                        await send({"type": "http.response.body", "body": err_bytes, "more_body": False})
                    else:
                        err_evt = json.dumps(
                            {"type": "error", "error": {"type": "upstream_error", "status": resp.status_code, "message": err_txt[:600]}},
                            ensure_ascii=False,
                        )
                        await send({"type": "http.response.body", "body": f"event: error\ndata: {err_evt}\n\n".encode("utf-8"), "more_body": False})
                    completed_ok = True
                    return

            if resp.status_code >= 400:
                err_bytes = await resp.aread()
                err_txt = err_bytes.decode("utf-8", "replace")
                _log_upstream_error(path, resp.status_code, err_txt, req_meta)
                if not headers_sent:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": resp.status_code,
                            "headers": [
                                (b"content-type", b"application/json; charset=utf-8"),
                                (b"content-length", str(len(err_bytes)).encode("ascii")),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": err_bytes, "more_body": False})
                else:
                    err_evt = json.dumps(
                        {"type": "error", "error": {"type": "upstream_error", "status": resp.status_code, "message": err_txt[:600]}},
                        ensure_ascii=False,
                    )
                    await send({"type": "http.response.body", "body": f"event: error\ndata: {err_evt}\n\n".encode("utf-8"), "more_body": False})
                completed_ok = True
                return

            await _ensure_sse_headers()
            aiter = resp.aiter_raw()
            next_chunk_task = None
            while True:
                if disconnected.is_set():
                    STATE["disconnected_cancels_total"] += 1
                    break
                if next_chunk_task is None:
                    next_chunk_task = asyncio.create_task(aiter.__anext__())
                disc_wait = asyncio.create_task(disconnected.wait())
                done, _ = await asyncio.wait(
                    {next_chunk_task, disc_wait},
                    timeout=SSE_KEEPALIVE_SEC,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                disc_wait.cancel()
                if disconnected.is_set():
                    next_chunk_task.cancel()
                    STATE["disconnected_cancels_total"] += 1
                    break
                if next_chunk_task in done:
                    try:
                        chunk = next_chunk_task.result()
                    except StopAsyncIteration:
                        completed_ok = True
                        break
                    except Exception:
                        break
                    next_chunk_task = None
                    if chunk:
                        await send({"type": "http.response.body", "body": chunk, "more_body": True})
                else:
                    await send({"type": "http.response.body", "body": b": keepalive\n\n", "more_body": True})

            if completed_ok:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        else:
            req = client.build_request(method, upstream_url, headers=fwd_headers, content=raw_body)
            send_task = asyncio.create_task(client.send(req, stream=True))
            disc_wait = asyncio.create_task(disconnected.wait())
            _, pending = await asyncio.wait({send_task, disc_wait}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            if disconnected.is_set() and not send_task.done():
                send_task.cancel()
                STATE["disconnected_cancels_total"] += 1
                return
            resp = await send_task
            read_task = asyncio.create_task(resp.aread())
            disc_wait2 = asyncio.create_task(disconnected.wait())
            _, pending2 = await asyncio.wait({read_task, disc_wait2}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending2:
                p.cancel()
            if disconnected.is_set() and not read_task.done():
                read_task.cancel()
                STATE["disconnected_cancels_total"] += 1
                return
            body_bytes = await read_task

            if resp.status_code == 400 and is_inference:
                err_txt = body_bytes.decode("utf-8", "replace")
                clamped = _try_extract_ctx_clamp(err_txt, parsed_payload)
                if clamped is not None:
                    await _force_close_upstream(resp, True)
                    STATE["auto_clamped_retry_total"] += 1
                    retry_body = json.dumps(clamped, ensure_ascii=False).encode("utf-8")
                    req2 = client.build_request(method, upstream_url, headers=fwd_headers, content=retry_body)
                    resp = await client.send(req2, stream=True)
                    body_bytes = await resp.aread()
                else:
                    _log_upstream_error(path, resp.status_code, err_txt, req_meta)
            elif resp.status_code >= 400:
                _log_upstream_error(path, resp.status_code, body_bytes.decode("utf-8", "replace"), req_meta)

            completed_ok = True
            resp_headers = []
            for hk, hv in resp.headers.raw:
                hkl = hk.lower()
                if hkl in (b"content-length", b"transfer-encoding", b"connection", b"content-encoding"):
                    continue
                resp_headers.append((hk, hv))
            resp_headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
            await send({"type": "http.response.start", "status": resp.status_code, "headers": resp_headers})
            await send({"type": "http.response.body", "body": body_bytes, "more_body": False})
    except asyncio.CancelledError:
        STATE["disconnected_cancels_total"] += 1
        raise
    except Exception as e:
        if not disconnected.is_set():
            try:
                await _send_json(send, 502, {"error": {"message": f"Upstream error: {str(e)[:300]}", "type": "proxy_error"}})
            except Exception:
                pass
    finally:
        watcher_task.cancel()
        await _force_close_upstream(resp, completed_ok)
        if is_inference:
            STATE["in_flight"] = max(0, STATE["in_flight"] - 1)


if __name__ == "__main__":
    uvicorn.run(app, host=LISTEN_HOST, port=LISTEN_PORT, log_level="warning", access_log=False)
