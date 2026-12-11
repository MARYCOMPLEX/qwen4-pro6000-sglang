# Copyright 2026 qwen4-pro6000-sglang contributors
# Licensed under the Apache License, Version 2.0
"""Offline unit tests for patches/patch_qwen4_detector.py incremental XML streaming."""

import json
import os
import re
import sys
import types
import unittest
from typing import Any, NamedTuple, Optional, Union

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "patches")))
import patch_qwen4_detector as patcher


def _load_incremental_harness():
    """Compile _IncrementalQwen4Stream in a minimal stub namespace for GPU-free CI testing."""

    class ToolCallItem(NamedTuple):
        tool_index: int
        name: Optional[str] = None
        parameters: str = ""

    class StreamingParseResult(NamedTuple):
        normal_text: str = ""
        calls: list = []

    class BaseFormatDetector:
        def __init__(self):
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    class ToolCallParseError(Exception):
        def __init__(self, msg, error_type="malformed"):
            super().__init__(msg)
            self.error_type = error_type

    class _Block(NamedTuple):
        name_line: str
        body: Optional[str]

    class _CallScanner:
        @staticmethod
        def _function_name_start(data, start):
            for h in ("\n<function=", "\r\n<function="):
                if data.startswith(h, start):
                    return start + len(h)
            if len(data) - start < 12:
                rest = data[start:]
                if any(h.startswith(rest) for h in ("\n<function=", "\r\n<function=")):
                    return None
            return -1

        @staticmethod
        def _partial_open_len(data, start):
            for sz in range(min(len("<tool_call>") - 1, len(data) - start), 0, -1):
                if data.endswith("<tool_call>"[:sz]):
                    return sz
            return 0

    def _function(name, tools):
        for t in tools or []:
            if t.type == "function" and t.function.name == name:
                return t.function
        return None

    def get_schema_properties(schema):
        return (schema or {}).get("properties") or {}

    def _schema_types(schema, root_schema):
        if isinstance(schema, dict) and isinstance(schema.get("type"), str):
            return frozenset({schema["type"]})
        return None

    def _parameter_key(line):
        if line.startswith("<parameter=") and line.endswith(">"):
            return line[len("<parameter=") : -1]
        return None

    def _decode_value(raw, schema, root_schema):
        types_s = _schema_types(schema, root_schema)
        if types_s == frozenset({"string"}):
            return raw
        try:
            return json.loads(raw)
        except Exception:
            return raw

    ns = {
        "json": json,
        "re": re,
        "Any": Any,
        "Optional": Optional,
        "Union": Union,
        "Tool": Any,
        "ToolCallItem": ToolCallItem,
        "StreamingParseResult": StreamingParseResult,
        "BaseFormatDetector": BaseFormatDetector,
        "ToolCallParseError": ToolCallParseError,
        "_Block": _Block,
        "_CallScanner": _CallScanner,
        "TOOL_CALL_OPEN": "<tool_call>",
        "TOOL_CALL_CLOSE": "</tool_call>",
        "_PARAMETER_OPEN": "<parameter=",
        "_PARAMETER_CLOSE": "</parameter>",
        "_CALL_END_RE": re.compile(r"</function>\r?\n</tool_call>"),
        "_CALL_END_OVERLAP": 25,
        "_STRING_ONLY": frozenset({"string"}),
        "_function": _function,
        "get_schema_properties": get_schema_properties,
        "_schema_types": _schema_types,
        "_parameter_key": _parameter_key,
        "_decode_value": _decode_value,
        "_malformed": lambda r: ToolCallParseError(r),
        "_decode_block": lambda b, t: ({"name": "", "arguments": {}}, 0),
        "logger": types.SimpleNamespace(debug=lambda *a, **k: None),
    }
    exec(patcher.PATCHED_CLASS, ns)
    return ns["Qwen4Detector"]


class TestIncrementalQwen4Stream(unittest.TestCase):
    def setUp(self):
        self.Detector = _load_incremental_harness()
        self.tools = [
            types.SimpleNamespace(
                type="function",
                function=types.SimpleNamespace(
                    name="write_file",
                    parameters={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "lines": {"type": "integer"},
                            "overwrite": {"type": "boolean"},
                        },
                    },
                ),
            ),
            types.SimpleNamespace(
                type="function",
                function=types.SimpleNamespace(
                    name="ping",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]

    def _run_stream(self, text, step):
        det = self.Detector()
        norms = []
        calls = {}
        chunk_cnt = 0
        for i in range(0, len(text), step):
            for seg in det.parse_streaming_segments(text[i : i + step], self.tools):
                if seg.normal_text:
                    norms.append(seg.normal_text)
                for c in seg.calls:
                    calls.setdefault(c.tool_index, [c.name, []])[1].append(c.parameters)
                    chunk_cnt += 1
        fin = det.finish(self.tools)
        if fin.normal_text:
            norms.append(fin.normal_text)
        for c in fin.calls:
            calls.setdefault(c.tool_index, [c.name, []])[1].append(c.parameters)
        parsed = [(v[0], json.loads("".join(v[1]))) for _, v in sorted(calls.items())]
        return "".join(norms), parsed, chunk_cnt

    def test_multiline_code_streams_incrementally(self):
        text = (
            'Starting now.\n'
            '<tool_call>\n<function=write_file>\n'
            '<parameter=path>\n/tmp/demo.py\n</parameter>\n'
            '<parameter=content>\ndef greet():\n    return "hello \\"world\\" \\n <div>"\n</parameter>\n'
            '<parameter=lines>\n2\n</parameter>\n'
            '<parameter=overwrite>\ntrue\n</parameter>\n'
            '</function>\n</tool_call>'
        )
        expected_args = {
            "path": "/tmp/demo.py",
            "content": 'def greet():\n    return "hello \\"world\\" \\n <div>"',
            "lines": 2,
            "overwrite": True,
        }
        for step in (1, 3, 7, 23, 500):
            norm, calls, cnt = self._run_stream(text, step)
            self.assertEqual(norm, "Starting now.\n")
            self.assertEqual(calls, [("write_file", expected_args)])
            if step == 3:
                self.assertGreaterEqual(cnt, 20)

    def test_empty_and_parallel_calls(self):
        text = (
            '<tool_call>\n<function=ping>\n</function>\n</tool_call>\n'
            '<tool_call>\n<function=write_file>\n<parameter=path>\n\n</parameter>\n'
            '<parameter=content>\na\n\nb\n\n</parameter>\n</function>\n</tool_call>'
        )
        for step in (1, 4, 17):
            norm, calls, _ = self._run_stream(text, step)
            self.assertEqual(norm, "")
            self.assertEqual(
                calls,
                [("ping", {}), ("write_file", {"path": "", "content": "a\n\nb\n"})],
            )


if __name__ == "__main__":
    unittest.main()
