# Copyright 2026 qwen4-pro6000-sglang contributors
# Licensed under the Apache License, Version 2.0
"""Offline unit tests for V3.2 pure-ASGI proxy sanitization & context clamping."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "proxy")))
import qwen4_proxy_v3 as p


class TestProxyV32(unittest.TestCase):
    def test_billing_header_strip_list(self):
        payload = {
            "model": "qwen4-35b-a3b-heretic",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=abc123;"},
                {"type": "text", "text": "You are a helpful coding assistant."},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }
        out = p._sanitize_qwen4_payload("/v1/messages", payload)
        self.assertEqual(len(out["system"]), 1)
        self.assertEqual(out["system"][0]["text"], "You are a helpful coding assistant.")

    def test_top_level_thinking_chat_completions(self):
        payload = {
            "model": "qwen4-35b-a3b-heretic",
            "thinking": {"type": "disabled"},
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "hi"}],
        }
        out = p._sanitize_qwen4_payload("/v1/chat/completions", payload)
        self.assertNotIn("thinking", out)
        self.assertNotIn("reasoning_effort", out)
        self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)

    def test_top_level_thinking_preserved_on_anthropic_messages(self):
        payload = {
            "model": "qwen4-35b-a3b-heretic",
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "messages": [{"role": "user", "content": "hi"}],
        }
        out = p._sanitize_qwen4_payload("/v1/messages", payload)
        self.assertIn("thinking", out)
        self.assertEqual(out["thinking"]["type"], "enabled")

    def test_reasoning_effort_mapping(self):
        for bad, expected_eff, expected_think in [
            ("medium", "high", None),
            ("none", None, False),
            ("off", None, False),
            ("minimal", None, False),
        ]:
            out = p._sanitize_qwen4_payload(
                "/v1/chat/completions",
                {"model": "qwen4", "reasoning_effort": bad, "messages": []},
            )
            self.assertEqual(out.get("reasoning_effort"), expected_eff)
            if expected_think is False:
                self.assertIs(out["chat_template_kwargs"]["enable_thinking"], False)

    def test_non_json_tool_arguments_repaired(self):
        payload = {
            "model": "qwen4",
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "1", "type": "function", "function": {"name": "sh", "arguments": "ls -la"}},
                        {"id": "2", "type": "function", "function": {"name": "num", "arguments": "42"}},
                    ],
                }
            ],
        }
        out = p._sanitize_qwen4_payload("/v1/chat/completions", payload)
        a1 = json.loads(out["messages"][0]["tool_calls"][0]["function"]["arguments"])
        a2 = json.loads(out["messages"][0]["tool_calls"][1]["function"]["arguments"])
        self.assertEqual(a1, {"_raw": "ls -la"})
        self.assertEqual(a2, {"value": 42})

    def test_ctx_clamp_extraction(self):
        err = (
            "This model's maximum context length is 745536 tokens. "
            "However, you requested 750000 tokens (740000 tokens from the input messages and 10000 tokens for the completion)."
        )
        clamped = p._try_extract_ctx_clamp(err, {"max_tokens": 10000, "messages": []})
        self.assertIsNotNone(clamped)
        self.assertEqual(clamped["max_tokens"], 745536 - 740000 - 64)


if __name__ == "__main__":
    unittest.main()
