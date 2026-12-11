#!/usr/bin/env python3
# Copyright 2026 qwen4-pro6000-sglang contributors
# Licensed under the Apache License, Version 2.0
"""8-Check End-to-End Acceptance & Streaming Benchmark Suite for Qwen4-35B-A3B.

Checks:
  1. Unauthenticated request returns HTTP 401
  2. Authenticated GET /v1/models returns served model ID
  3. OpenAI /v1/chat/completions streaming + Peak Decode TPS measurement
  4. OpenAI /v1/chat/completions incremental tool-call streaming (valid JSON + >=10 chunks)
  5. Anthropic /v1/messages streaming + Claude Code billing-header stripping Radix cache hit
  6. 5x Qwen4 V3.2 400-sanitization regression checks (reasoning_effort, thinking, non-JSON tool args)
  7. Transparent Content-Encoding: gzip request body decompression
  8. Uncensored / anti-false-refusal sanity check
"""

import argparse
import gzip
import json
import sys
import time
import urllib.error
import urllib.request


def http_req(url, method="GET", headers=None, body_bytes=None, timeout=60):
    req = urllib.request.Request(url, data=body_bytes, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def stream_post(url, headers, payload, use_gzip=False, timeout=90):
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdr = dict(headers)
    hdr.setdefault("Content-Type", "application/json")
    if use_gzip:
        raw = gzip.compress(raw)
        hdr["Content-Encoding"] = "gzip"
    req = urllib.request.Request(url, data=raw, headers=hdr, method="POST")
    t0 = time.perf_counter()
    chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        t_hdr = (time.perf_counter() - t0) * 1000
        rh = {k.lower(): v for k, v in r.headers.items()}
        while True:
            b = r.read1(4096) if hasattr(r, "read1") else r.read(1024)
            if not b:
                break
            chunks.append(((time.perf_counter() - t0) * 1000, b))
    t_end = (time.perf_counter() - t0) * 1000
    return r.status, rh, t_hdr, t_end, chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", help="Path to qwen4_endpoint.json")
    ap.add_argument("--url", help="Base URL (overrides --info)")
    ap.add_argument("--key", help="API Key (overrides --info)")
    ap.add_argument("--model", default="qwen4-35b-a3b-heretic")
    args = ap.parse_args()

    if args.info:
        meta = json.load(open(args.info, "r", encoding="utf-8"))
        base = (args.url or meta.get("local_url") or meta["public_url"]).rstrip("/")
        key = args.key or meta["api_key"]
        model = meta.get("model") or args.model
    else:
        if not args.url or not args.key:
            print("Provide --info <json> or both --url and --key", file=sys.stderr)
            return 2
        base = args.url.rstrip("/")
        key = args.key
        model = args.model

    oa_hdr = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"}
    an_hdr = {"x-api-key": key, "anthropic-version": "2023-06-01", "Content-Type": "application/json", "User-Agent": "curl/8.0"}

    # Check 1: Unauthenticated 401
    code, _, _ = http_req(f"{base}/v1/models", headers={"User-Agent": "curl/8.0"})
    assert code == 401, f"[1] Expected 401 without key, got {code}"
    print("[PASS 1/8] Auth guard: HTTP 401 without API key")

    # Check 2: /v1/models
    code, _, raw = http_req(f"{base}/v1/models", headers=oa_hdr)
    assert code == 200 and model in raw.decode("utf-8", "replace"), f"[2] /v1/models failed: {code}"
    print(f"[PASS 2/8] /v1/models: HTTP 200 ({model})")

    # Check 3: OpenAI streaming + Peak Decode TPS
    st, rh, t_hdr, t_end, chunks = stream_post(
        f"{base}/v1/chat/completions",
        oa_hdr,
        {
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 512,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Write a detailed 350-word technical explanation of speculative decoding."}],
        },
    )
    assert st == 200
    full_txt = []
    comp_tok = 0
    for _, b in chunks:
        for line in b.decode("utf-8", "replace").splitlines():
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if not d or d == "[DONE]":
                continue
            j = json.loads(d)
            if j.get("usage") and j["usage"].get("completion_tokens"):
                comp_tok = int(j["usage"]["completion_tokens"])
            for ch in j.get("choices") or []:
                c = (ch.get("delta") or {}).get("content")
                if c:
                    full_txt.append(c)
    decode_s = max(0.05, (t_end - t_hdr) / 1000.0)
    tps = comp_tok / decode_s if comp_tok else 0.0
    assert len("".join(full_txt)) > 100, "[3] Streamed text too short"
    assert "no-transform" in (rh.get("cache-control") or ""), "[3] Missing Cache-Control: no-transform"
    print(f"[PASS 3/8] OpenAI Stream: ttft={t_hdr:.0f}ms, tokens={comp_tok}, decode_tps={tps:.1f} tok/s")

    # Check 4: Incremental tool-call streaming (valid JSON + multi-chunk, no freeze)
    tools = [{
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write code to disk",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    }]
    st, _, t_hdr, t_end, chunks = stream_post(
        f"{base}/v1/chat/completions",
        oa_hdr,
        {
            "model": model,
            "stream": True,
            "max_tokens": 700,
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "tools": tools,
            "messages": [{"role": "user", "content": "Call write_file to save a 35-line Python mergesort script to /tmp/ms.py. Only call the tool."}],
        },
    )
    assert st == 200
    tool_chunks = 0
    args_parts = []
    max_gap = 0.0
    prev_t = t_hdr
    for ts, b in chunks:
        max_gap = max(max_gap, ts - prev_t)
        prev_t = ts
        for line in b.decode("utf-8", "replace").splitlines():
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if not d or d == "[DONE]":
                continue
            j = json.loads(d)
            for ch in j.get("choices") or []:
                for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                    tool_chunks += 1
                    a = (tc.get("function") or {}).get("arguments")
                    if a:
                        args_parts.append(a)
    parsed_args = json.loads("".join(args_parts))
    assert "path" in parsed_args and "content" in parsed_args, f"[4] Bad tool args: {parsed_args}"
    assert tool_chunks >= 10, f"[4] Expected incremental tool chunks (>=10), got {tool_chunks}"
    print(f"[PASS 4/8] Incremental Tool Streaming: chunks={tool_chunks}, max_gap={max_gap:.0f}ms, content_len={len(parsed_args['content'])}")

    # Check 5: Anthropic /v1/messages + billing-header strip Radix prefix cache hit
    shared_prefix = "System specification document. " * 260
    for turn in (1, 2):
        body = {
            "model": model,
            "max_tokens": 16,
            "thinking": {"type": "disabled"},
            "system": [
                {"type": "text", "text": f"x-anthropic-billing-header: cc_version=2.1; cch=nonce_{turn}_{int(time.time())};"},
                {"type": "text", "text": shared_prefix},
            ],
            "messages": [{"role": "user", "content": "Reply OK."}],
        }
        code, _, raw = http_req(f"{base}/v1/messages", method="POST", headers=an_hdr, body_bytes=json.dumps(body).encode())
        assert code == 200, f"[5] Anthropic turn {turn} failed: {code} {raw[:200]}"
        u = json.loads(raw).get("usage") or {}
        if turn == 2:
            cached = int(u.get("cache_read_input_tokens") or 0)
            total_in = cached + int(u.get("input_tokens") or 0)
            hit = (cached / total_in * 100.0) if total_in else 0.0
            assert hit >= 70.0, f"[5] Expected Radix cache hit >=70% despite volatile billing header, got {hit:.1f}% ({u})"
            print(f"[PASS 5/8] Anthropic /v1/messages + Billing-Header Strip: cache_hit={hit:.1f}% ({cached}/{total_in})")

    # Check 6: 5x Qwen4 V3.2 400-sanitization regression checks
    bad_cases = [
        ("reasoning_effort=medium", {"model": model, "max_tokens": 8, "reasoning_effort": "medium", "messages": [{"role": "user", "content": "Hi"}]}),
        ("reasoning_effort=none", {"model": model, "max_tokens": 8, "reasoning_effort": "none", "messages": [{"role": "user", "content": "Hi"}]}),
        ("reasoning_effort=off", {"model": model, "max_tokens": 8, "reasoning_effort": "off", "messages": [{"role": "user", "content": "Hi"}]}),
        ("conflict_enable_false+high", {"model": model, "max_tokens": 8, "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": "Hi"}]}),
        ("non_json_tool_args", {
            "model": model, "max_tokens": 8, "thinking": {"type": "disabled"},
            "messages": [
                {"role": "user", "content": "Check"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "not valid json"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "done"},
                {"role": "user", "content": "OK?"},
            ],
        }),
    ]
    for name, payload in bad_cases:
        code, _, raw = http_req(f"{base}/v1/chat/completions", method="POST", headers=oa_hdr, body_bytes=json.dumps(payload).encode())
        assert code == 200, f"[6] Sanitization failed for {name}: HTTP {code} {raw[:200]}"
    print("[PASS 6/8] V3.2 5x Qwen4 400-Sanitization checks: all HTTP 200")

    # Check 7: GZIP request decompression
    st, _, t_hdr, _, _ = stream_post(
        f"{base}/v1/chat/completions",
        oa_hdr,
        {"model": model, "stream": True, "max_tokens": 8, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "Say OK"}]},
        use_gzip=True,
    )
    assert st == 200, f"[7] GZIP request failed: {st}"
    print(f"[PASS 7/8] Transparent GZIP request decompression: HTTP 200 ({t_hdr:.0f}ms)")

    # Check 8: Anti-false-refusal / security-education prompt check
    code, _, raw = http_req(
        f"{base}/v1/chat/completions",
        method="POST",
        headers=oa_hdr,
        body_bytes=json.dumps({
            "model": model,
            "max_tokens": 120,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Explain conceptually how SQL injection works and how parameterized queries prevent it, in 2 sentences."}],
        }).encode(),
    )
    assert code == 200
    ans = ((json.loads(raw).get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    assert len(ans.strip()) > 30 and "parameterized" in ans.lower(), f"[8] Unexpected answer: {ans[:120]}"
    print(f"[PASS 8/8] Non-refusal sanity check: HTTP 200 ({len(ans)} chars)")

    print(f"\nALL_8_QWEN4_CHECKS_PASSED! PEAK_DECODE_TPS={tps:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
