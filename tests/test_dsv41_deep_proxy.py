#!/usr/bin/env python3
"""Comprehensive unit + mock E2E test suite for dsv41_deep_proxy.py v4.0.0.

Run with:
    cd /tmp && python3 -W error::ResourceWarning -m unittest -v /tmp/v40_work/test_dsv41_deep_proxy_v40.py
"""

from __future__ import annotations

import copy
import http.client
import http.server
import io
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
import unittest
from typing import Any
from unittest import mock

import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import dsv41_deep_proxy as proxy


# ---------- Reusable Mock Upstream & Proxy Harness ----------

class _MockServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockUpstream:
    """In-process mock TensorFold/OpenAI upstream server for deterministic E2E tests."""

    def __init__(self, handler_fn: Any = None, health_ok: bool = True, health_delay: float = 0.0) -> None:
        self.handler_fn = handler_fn
        self.health_ok = health_ok
        self.health_delay = health_delay
        self.health_calls = 0
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.server: _MockServer | None = None
        self.thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        parent = self

        class MockHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.split("?")[0] == "/health":
                    with parent._lock:
                        parent.health_calls += 1
                    if parent.health_delay > 0:
                        time.sleep(parent.health_delay)
                    if parent.health_ok:
                        body = json.dumps({"status": "ok"}).encode("utf-8")
                        self.send_response(200)
                    else:
                        body = json.dumps({"status": "down"}).encode("utf-8")
                        self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        self.wfile.write(body)
                    except OSError:
                        pass
                    return
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                rec = {"path": self.path, "payload": payload, "headers": dict(self.headers)}
                with parent._lock:
                    idx = len(parent.requests)
                    parent.requests.append(rec)
                if parent.handler_fn is None:
                    resp_obj = make_chat_resp("default ok")
                    self._reply_json(200, resp_obj)
                    return
                result = parent.handler_fn(idx, self.path, payload, self)
                if result is None:
                    return  # handler wrote raw SSE directly
                status, resp_obj = result
                self._reply_json(status, resp_obj)

            def _reply_json(self, status: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

        self.server = _MockServer(("127.0.0.1", 0), MockHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None


class ProxyHarness:
    def __init__(self, upstream_url: str, **cfg_kwargs: Any) -> None:
        defaults: dict[str, Any] = {
            "upstream_url": upstream_url,
            "upstream_model": "DeepSeek-V4.1-Flash-1214",
            "deep_n": 3,
            "max_n": 4,
            "concurrency": 2,
            "verify_code": True,
            "sse_keepalive_s": 15.0,
            "health_timeout_s": 2.0,
            "health_cache_ttl_s": 2.0,
        }
        defaults.update(cfg_kwargs)
        self.cfg = proxy.ProxyConfig(**defaults)
        self.server: proxy.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> int:
        self.server = proxy.ThreadingHTTPServer(("127.0.0.1", 0), proxy.make_handler(self.cfg))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self.port

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            hdrs = dict(headers or {})
            body = None
            if payload is not None:
                body = json.dumps(payload).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
                hdrs["Content-Length"] = str(len(body))
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_hdrs, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def request_sse(
        self,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
    ) -> tuple[int, dict[str, str], str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            hdrs = dict(headers or {})
            body = json.dumps(payload).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(body))
            conn.request("POST", path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_hdrs, raw
        finally:
            conn.close()


def make_chat_resp(
    content: str | None = "ok",
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    pt: int = 100,
    ct: int = 50,
    reasoning_content: str | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-up-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "DeepSeek-V4.1-Flash-1214",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
    }


def make_responses_resp(
    text: str | None = "ok",
    function_calls: list[dict[str, Any]] | None = None,
    status: str = "completed",
    it: int = 100,
    ot: int = 50,
) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    if text is not None:
        out.append({
            "id": "msg_1",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    if function_calls:
        for idx, fc in enumerate(function_calls):
            out.append({
                "id": f"fc_{idx}",
                "type": "function_call",
                "status": "completed",
                "call_id": f"call_{idx}",
                "name": fc["name"],
                "arguments": fc["arguments"],
            })
    return {
        "id": "resp_up_1",
        "object": "response",
        "status": status,
        "model": "DeepSeek-V4.1-Flash-1214",
        "output": out,
        "usage": {"input_tokens": it, "output_tokens": ot, "total_tokens": it + ot},
    }


def parse_sse_chunks(raw_sse: str) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for line in raw_sse.splitlines():
        if line.startswith("data: "):
            val = line[6:].strip()
            if val == "[DONE]":
                continue
            chunks.append(json.loads(val))
    return chunks


def write_mock_chat_sse(handler: http.server.BaseHTTPRequestHandler, deltas: list[dict[str, Any]], usage: dict[str, int] | None = None, stream_id: str = "chatcmpl-upstream-999") -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    for d in deltas:
        ch = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": "DeepSeek-V4.1-Flash-1214",
            "choices": [{"index": 0, "delta": d, "finish_reason": None}],
        }
        handler.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
        handler.wfile.flush()
    fin: dict[str, Any] = {
        "id": stream_id,
        "object": "chat.completion.chunk",
        "created": 1700000001,
        "model": "DeepSeek-V4.1-Flash-1214",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    if usage is not None:
        fin["usage"] = usage
    handler.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode("utf-8"))
    handler.wfile.flush()


# ---------- Group A: Sandbox Verifier Unit Tests ----------

class TestSandboxVerifierV40(unittest.TestCase):
    def test_default_images_and_fallback(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/bin/docker"):
            v = proxy.SandboxVerifier(enabled=True)
            self.assertEqual(v.py_image, "local/pytorch:26.07-py3")
            self.assertEqual(v.cpp_image, "local/pytorch:26.07-py3")
            self.assertEqual(v.fallback_py_image, "python:3.12-slim")

            # Fallback to python:3.12-slim when local/pytorch missing
            def fake_exists(img: str) -> bool:
                return img == "python:3.12-slim"

            with mock.patch.object(v, "_image_exists", side_effect=fake_exists):
                self.assertEqual(v._select_image("python"), "python:3.12-slim")
                self.assertIsNone(v._select_image("cpp"))

        # Check CLI defaults too
        with mock.patch.object(sys, "argv", ["dsv41_deep_proxy.py"]):
            args = proxy.parse_args()
            self.assertEqual(args.py_image, "local/pytorch:26.07-py3")
            self.assertEqual(args.cpp_image, "local/pytorch:26.07-py3")

    def test_ast_python_safety_allows_while_true_and_import_smoke(self) -> None:
        # while True MUST be allowed (timeout 5 protects execution!)
        loop_code = "def run():\n    while True:\n        break\nrun()\n"
        s = proxy.analyze_python_ast_safety(loop_code)
        self.assertTrue(s["safe_to_run"])

        # Comments/strings mentioning input() or requests MUST NOT trigger skip!
        comment_code = '# Do not call input() or import requests\nx = "requests.get()"\ndef add(a, b):\n    return a + b\n'
        s2 = proxy.analyze_python_ast_safety(comment_code)
        self.assertTrue(s2["safe_to_run"])
        self.assertFalse(s2["has_exec_markers"])

        # Real interactive input(), network, GUI, file-write MUST skip runtime
        self.assertFalse(proxy.analyze_python_ast_safety("x = input('name: ')")["safe_to_run"])
        self.assertFalse(proxy.analyze_python_ast_safety("import requests\nrequests.get('http://x')")["safe_to_run"])
        self.assertFalse(proxy.analyze_python_ast_safety("import tkinter\ntkinter.Tk()")["safe_to_run"])
        self.assertFalse(proxy.analyze_python_ast_safety("import matplotlib.pyplot as plt\nplt.show()")["safe_to_run"])
        self.assertFalse(proxy.analyze_python_ast_safety("open('out.txt', 'w').write('hi')")["safe_to_run"])
        self.assertFalse(proxy.analyze_python_ast_safety("from pathlib import Path\nPath('a').write_text('x')")["safe_to_run"])

        # Pure library code without assert/print MUST run compile+import-smoke
        with mock.patch("shutil.which", return_value="/usr/bin/docker"):
            v = proxy.SandboxVerifier(enabled=True)
            with mock.patch.object(v, "_select_image", return_value="local/pytorch:26.07-py3"), \
                 mock.patch.object(v, "_run_docker", return_value=(0, proxy.PY_COMPILED_SENTINEL, "", 12, False)) as m_run:
                res = v.verify_snippet("python", "def square(x: int) -> int:\n    return x * x\n")
                self.assertIsNotNone(res)
                self.assertEqual(res["mode"], "compile+import-smoke")
                self.assertEqual(res["status"], "PASS")
                inner_cmd = m_run.call_args.kwargs["inner_cmd"]
                self.assertIn("python3 -I /tmp/cand.py", inner_cmd)

    def test_missing_third_party_module_soft_fallback(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/bin/docker"):
            v = proxy.SandboxVerifier(enabled=True)
            with mock.patch.object(v, "_select_image", return_value="local/pytorch:26.07-py3"):
                # Missing 3rd-party module AFTER py_compile -> IMPORT_UNAVAILABLE (ok=True!)
                with mock.patch.object(
                    v,
                    "_run_docker",
                    return_value=(1, proxy.PY_COMPILED_SENTINEL, "ModuleNotFoundError: No module named 'pydantic_settings'", 20, False),
                ):
                    res = v.verify_snippet("python", "import pydantic_settings\nprint('hi')\n")
                    self.assertEqual(res["status"], "IMPORT_UNAVAILABLE")
                    self.assertTrue(res["ok"])
                    self.assertIn("py_compile", res["mode"])

                # SyntaxError (py_compile failed -> no sentinel) -> genuine FAIL
                with mock.patch.object(
                    v,
                    "_run_docker",
                    return_value=(1, "", "SyntaxError: invalid syntax", 10, False),
                ):
                    res_syn = v.verify_snippet("python", "def broken(:\n    pass\n")
                    self.assertEqual(res_syn["status"], "FAIL")
                    self.assertFalse(res_syn["ok"])

                # Bad import from stdlib -> genuine FAIL (NOT downgraded!)
                self.assertIsNone(proxy.detect_missing_third_party_import("ImportError: cannot import name 'nope' from 'math'"))
                self.assertIsNone(proxy.detect_missing_third_party_import("ModuleNotFoundError: No module named 'mymod'", staged_modules={"mymod"}))

    def test_cpp_asan_ubsan_timeout8_and_docker_rm_cleanup(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/bin/docker"):
            v = proxy.SandboxVerifier(enabled=True, timeout_s=10.0)
            with mock.patch.object(v, "_select_image", return_value="local/pytorch:26.07-py3"):
                captured_cmds: list[list[str]] = []

                def fake_subproc_ok(cmd: list[str], **kwargs: Any) -> mock.MagicMock:
                    captured_cmds.append(cmd)
                    m = mock.MagicMock()
                    m.returncode = 0
                    m.stdout = b"all tests passed\n"
                    m.stderr = b""
                    return m

                cpp_code = "#include <iostream>\nint main() { std::cout << 42; return 0; }\n"
                with mock.patch("subprocess.run", side_effect=fake_subproc_ok):
                    res = v.verify_snippet("cpp", cpp_code)
                self.assertTrue(res["ok"])
                self.assertEqual(res["mode"], "g++20-asan+run")
                cmd = captured_cmds[0]
                self.assertIn("--name", cmd)
                cname = cmd[cmd.index("--name") + 1]
                self.assertTrue(cname.startswith("dsv41-sbx-"))
                inner = cmd[-1]
                self.assertIn("timeout 8 g++ -std=c++20", inner)
                self.assertIn("-fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g", inner)
                self.assertIn("ASAN_OPTIONS=detect_leaks=0:halt_on_error=1", inner)
                self.assertIn("-Wall -Wextra -Werror=return-type", inner)

                # TimeoutExpired MUST trigger `docker rm -f <cname>` cleanup in finally!
                captured_cmds.clear()

                def fake_subproc_timeout(cmd: list[str], **kwargs: Any) -> mock.MagicMock:
                    captured_cmds.append(cmd)
                    if cmd[:2] == ["docker", "run"]:
                        raise subprocess.TimeoutExpired(cmd, 10.0)
                    m = mock.MagicMock()
                    m.returncode = 0
                    m.stdout = b""
                    m.stderr = b""
                    return m

                with mock.patch("subprocess.run", side_effect=fake_subproc_timeout):
                    res_to = v.verify_snippet("cpp", cpp_code)
                self.assertFalse(res_to["ok"])
                self.assertEqual(res_to["returncode"], 124)
                self.assertEqual(len(captured_cmds), 2)
                run_cname = captured_cmds[0][captured_cmds[0].index("--name") + 1]
                self.assertEqual(captured_cmds[1], ["docker", "rm", "-f", run_cname])

    def test_cuda_sql_json_yaml_verifiers(self) -> None:
        with mock.patch("shutil.which", return_value="/usr/bin/docker"):
            v = proxy.SandboxVerifier(enabled=True)
            with mock.patch.object(v, "_select_image", return_value="local/pytorch:26.07-py3"):
                # CUDA nvcc compile-only check
                with mock.patch.object(v, "_run_docker", return_value=(0, "", "", 55, False)) as m_cu:
                    cu_code = "__global__ void add(float* a, float* b) { int i = threadIdx.x; a[i] += b[i]; }\n"
                    res_cu = v.verify_snippet("cuda", cu_code)
                    self.assertEqual(res_cu["status"], "PASS")
                    self.assertEqual(res_cu["mode"], "nvcc-compile")
                    self.assertIn("nvcc -std=c++20 -c /tmp/cand.cu -o /tmp/cand.o", m_cu.call_args.kwargs["inner_cmd"])

                # CUDA missing nvcc -> TOOL_UNAVAILABLE (soft pass)
                with mock.patch.object(v, "_run_docker", return_value=(125, "", "", 5, False)):
                    res_cu2 = v.verify_snippet("cuda", cu_code)
                    self.assertEqual(res_cu2["status"], "TOOL_UNAVAILABLE")
                    self.assertTrue(res_cu2["ok"])

                # SQL: Postgres & ClickHouse dialect soft-pass (no false positives!)
                res_pg = v.verify_snippet("sql", "CREATE TABLE t (id BIGSERIAL, data JSONB); SELECT data::text FROM t;")
                self.assertEqual(res_pg["status"], "DIALECT_UNAVAILABLE")
                self.assertTrue(res_pg["ok"])

                res_ch = v.verify_snippet("sql", "CREATE TABLE ev (id UInt64) ENGINE = MergeTree() ORDER BY id;")
                self.assertEqual(res_ch["status"], "DIALECT_UNAVAILABLE")
                self.assertTrue(res_ch["ok"])

                # SQL: Run actual SQLITE_VERIFY_SCRIPT locally to verify behavior!
                p_ok = subprocess.run(
                    [sys.executable, "-c", proxy.SQLITE_VERIFY_SCRIPT],
                    input=b"CREATE TABLE u(id INT); INSERT INTO u VALUES (1); SELECT * FROM u;",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                self.assertEqual(p_ok.returncode, 0)
                p_bad = subprocess.run(
                    [sys.executable, "-c", proxy.SQLITE_VERIFY_SCRIPT],
                    input=b"SELEC * FORM users;",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                self.assertNotEqual(p_bad.returncode, 0)
                p_noschema = subprocess.run(
                    [sys.executable, "-c", proxy.SQLITE_VERIFY_SCRIPT],
                    input=b"SELECT id, name FROM existing_users WHERE active = 1;",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                self.assertEqual(p_noschema.returncode, 0)

                # JSON local validation
                self.assertTrue(v.verify_snippet("json", '{"port": 8080, "ok": true}')["ok"])
                self.assertFalse(v.verify_snippet("json", '{"port": 8080,}')["ok"])

                # JSON/YAML extraction gated on user prompt asking for config
                text_json = 'Here is config:\n```json\n{"a": 1}\n```\n'
                self.assertIsNotNone(proxy.extract_verifiable_bundle(text_json, user_prompt="Write a JSON config"))
                self.assertIsNone(proxy.extract_verifiable_bundle(text_json, user_prompt="Explain TCP congestion control"))

                # YAML docker validation + missing PyYAML soft pass
                with mock.patch.object(v, "_run_docker", return_value=(125, "", "", 5, False)):
                    res_y = v.verify_snippet("yaml", "name: test\nversion: 1\n")
                    self.assertEqual(res_y["status"], "TOOL_UNAVAILABLE")
                    self.assertTrue(res_y["ok"])

    def test_multi_file_extraction_and_staging(self) -> None:
        # C++ header + main pair with bold filename & comment hints
        cpp_reply = (
            "Here is the header:\n\n"
            "**ringbuf.hpp**\n"
            "```cpp\n"
            "#pragma once\n"
            "inline int double_val(int x) { return x * 2; }\n"
            "```\n\n"
            "And the test driver:\n"
            "```cpp\n"
            "// main.cpp\n"
            "#include \"ringbuf.hpp\"\n"
            "#include <cassert>\n"
            "int main() { assert(double_val(21) == 42); return 0; }\n"
            "```\n"
        )
        bundle = proxy.extract_verifiable_bundle(cpp_reply)
        self.assertIsNotNone(bundle)
        self.assertTrue(bundle["multi_file"])
        self.assertEqual(bundle["lang"], "cpp")
        self.assertEqual(set(bundle["files"].keys()), {"ringbuf.hpp", "main.cpp"})
        self.assertEqual(bundle["entry"], "main.cpp")

        # Python module + test pair
        py_reply = (
            "```python\n"
            "# math_utils.py\n"
            "def fib(n: int) -> int:\n"
            "    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
            "```\n\n"
            "```python\n"
            "# test_math_utils.py\n"
            "from math_utils import fib\n"
            "assert fib(6) == 8\n"
            "```\n"
        )
        py_bundle = proxy.extract_verifiable_bundle(py_reply)
        self.assertTrue(py_bundle["multi_file"])
        self.assertEqual(py_bundle["entry"], "test_math_utils.py")
        self.assertEqual(set(py_bundle["files"].keys()), {"math_utils.py", "test_math_utils.py"})

        # Path traversal sanitized away
        self.assertIsNone(proxy.sanitize_rel_path("../../etc/passwd"))
        self.assertIsNone(proxy.sanitize_rel_path("/etc/passwd"))
        self.assertEqual(proxy.sanitize_rel_path("./src/foo.hpp"), "src/foo.hpp")

        # Verify multi-file staging passes JSON manifest and -I/tmp
        with mock.patch("shutil.which", return_value="/usr/bin/docker"):
            v = proxy.SandboxVerifier(enabled=True)
            with mock.patch.object(v, "_select_image", return_value="local/pytorch:26.07-py3"), \
                 mock.patch.object(v, "_run_docker", return_value=(0, "", "", 40, False)) as m_run:
                res = v.verify_bundle(bundle)
                self.assertTrue(res["ok"])
                self.assertEqual(set(res["files"]), {"ringbuf.hpp", "main.cpp"})
                self.assertIn("-I/tmp /tmp/main.cpp", m_run.call_args.kwargs["inner_cmd"])
                staged = json.loads(m_run.call_args.kwargs["stdin_bytes"].decode("utf-8"))
                self.assertIn("ringbuf.hpp", staged)
                self.assertIn("main.cpp", staged)

    def test_untruncated_verification(self) -> None:
        long_prose = "Explanation line.\n" * 900  # ~16,200 chars (>12,000 synth truncation cap!)
        full_reply = long_prose + "\n```python\ndef compute(x):\n    return x * 3\nassert compute(7) == 21\n```\n"
        resp = make_chat_resp(full_reply)
        cand = proxy.extract_candidate_summary(resp, max_chars=12000)
        # Synthesis summary is truncated (code cut off!), but raw_content is UNTRUNCATED!
        self.assertNotIn("assert compute(7)", cand["content"])
        self.assertIn("assert compute(7)", cand["raw_content"])

        with mock.patch("shutil.which", return_value="/usr/bin/docker"):
            v = proxy.SandboxVerifier(enabled=True)
            with mock.patch.object(v, "_select_image", return_value="local/pytorch:26.07-py3"), \
                 mock.patch.object(v, "_run_docker", return_value=(0, proxy.PY_COMPILED_SENTINEL, "", 15, False)):
                res, bundle = proxy.verify_single_candidate(v, cand, proxy.Stats())
                self.assertIsNotNone(res)
                self.assertTrue(res["ok"])
                self.assertIn("assert compute(7)", bundle["code"])


# ---------- Group B: Consensus, Routing, Tool Validator, KV-Preservation Unit Tests ----------

class TestMaxIQUnitsV40(unittest.TestCase):
    def test_canonical_consensus_and_code_fence_ban(self) -> None:
        # Canonical fraction vs decimal in \boxed{}
        c1 = {"raw_content": "Step 1...\nTherefore $\\boxed{\\frac{1}{2}}$.", "content": "Step 1..."}
        c2 = {"raw_content": "By symmetry the answer is \\boxed{0.50}.", "content": "By symmetry..."}
        self.assertTrue(proxy.candidates_agree(c1, c2))

        # MCQ canonical consensus
        m1 = {"raw_content": "Analysis...\nFinal answer: (B)", "content": "Analysis..."}
        m2 = {"raw_content": "Reasoning...\nAnswer: Option B", "content": "Reasoning..."}
        self.assertTrue(proxy.candidates_agree(m1, m2))

        # Disagreement
        d1 = {"raw_content": "Thus \\boxed{42}.", "content": "Thus \\boxed{42}."}
        d2 = {"raw_content": "Thus \\boxed{48}.", "content": "Thus \\boxed{48}."}
        self.assertFalse(proxy.candidates_agree(d1, d2))

        # STRICTLY FORBID unverified consensus whenever ANY candidate contains code fences!
        code_same = "```python\ndef f(x):\n    return x + 1\n```"
        cc1 = {"raw_content": code_same, "content": code_same}
        cc2 = {"raw_content": code_same, "content": code_same}
        self.assertFalse(proxy.candidates_agree(cc1, cc2))
        self.assertFalse(proxy.is_short_factual_consensus(cc1, cc2))

    def test_mid_tool_routing_and_failure_escalation(self) -> None:
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]

        # Clean mid_tool turn -> passthrough medium on BOTH xhigh and max!
        clean_chat = {
            "model": "DeepSeek-V4.1-Flash-1214",
            "reasoning_effort": "xhigh",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Check tests"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "1", "content": '{"exit_code": 0, "errors": 0, "stdout": "12 passed, 0 failed"}'},
            ],
        }
        mode_x, lbl_x = proxy.resolve_effort_route(clean_chat, "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(mode_x, "passthrough")
        self.assertTrue(lbl_x.endswith("->medium"))

        clean_chat_max = dict(clean_chat, reasoning_effort="max")
        mode_m, lbl_m = proxy.resolve_effort_route(clean_chat_max, "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(mode_m, "passthrough")
        self.assertTrue(lbl_m.endswith("->medium"))

        # Error mid_tool turn -> diagnostic TTS (N=2) on BOTH xhigh and max!
        for err_text in [
            "Traceback (most recent call last):\n  File 'a.py', line 1\nZeroDivisionError: division by zero",
            "pytest output: 1 FAILED in 0.12s",
            "gcc error: expected ';' before '}' token",
            "AssertionError: expected 5 got 4",
            "panic: runtime error: index out of range",
            "Process exited with code 2",
        ]:
            err_chat = copy.deepcopy(clean_chat)
            err_chat["messages"][-1]["content"] = err_text
            mode_e, _ = proxy.resolve_effort_route(err_chat, "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(mode_e, "diagnostic", f"Failed to escalate on: {err_text}")

            err_chat_max = dict(err_chat, reasoning_effort="max")
            mode_em, _ = proxy.resolve_effort_route(err_chat_max, "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(mode_em, "diagnostic")

        # Also /v1/responses mid-tool error & clean checks
        resp_clean = {
            "model": "DeepSeek-V4.1-Flash-1214",
            "reasoning": {"effort": "max"},
            "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Run tests"}]},
                {"type": "function_call_output", "call_id": "c1", "output": "OK exit code 0"},
            ],
        }
        self.assertEqual(proxy.resolve_effort_route(resp_clean, "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1214", is_responses=True)[0], "passthrough")
        resp_err = copy.deepcopy(resp_clean)
        resp_err["input"][-1]["output"] = "FAILED tests/test_core.py::test_a - AssertionError"
        self.assertEqual(proxy.resolve_effort_route(resp_err, "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1214", is_responses=True)[0], "diagnostic")

    def test_kv_cache_preserving_injection(self) -> None:
        # When trailing message is role="tool", MUST NOT mutate earlier user message!
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "ORIGINAL_USER_PREFIX_50K"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "Traceback: AssertionError"},
        ]
        injected = proxy.inject_lens(msgs, "root_cause angle")
        self.assertEqual(injected[1]["content"], "ORIGINAL_USER_PREFIX_50K")
        self.assertEqual(len(injected), 5)
        self.assertEqual(injected[-1]["role"], "user")
        self.assertIn("root_cause angle", injected[-1]["content"])

        # When trailing message IS role="user", mutate msgs[-1] in place
        simple = [{"role": "user", "content": "Hello"}]
        injected2 = proxy.inject_lens(simple, "angle1")
        self.assertEqual(len(injected2), 1)
        self.assertTrue(injected2[0]["content"].startswith("Hello"))

        # Same for /v1/responses input list ending with function_call_output
        inp = [
            {"role": "user", "content": [{"type": "input_text", "text": "ORIG_CODEX_PROMPT"}]},
            {"type": "function_call_output", "call_id": "c1", "output": "error: boom"},
        ]
        inj_resp = proxy.inject_responses_note(inp, "\n\n[angle]")
        self.assertEqual(inj_resp[0]["content"][0]["text"], "ORIG_CODEX_PROMPT")
        self.assertEqual(len(inj_resp), 3)
        self.assertEqual(inj_resp[-1]["role"], "user")

    def test_local_json_schema_tool_validator(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_files",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string"},
                            "limit": {"type": "integer"},
                            "mode": {"type": "string", "enum": ["fast", "deep"]},
                        },
                        "required": ["pattern"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
        # Valid call
        self.assertEqual(
            proxy.validate_tool_calls([{"function": {"name": "search_files", "arguments": '{"pattern":"*.py","limit":10,"mode":"fast"}'}}], tools),
            [],
        )
        # Unknown tool
        errs1 = proxy.validate_tool_calls([{"function": {"name": "nonexistent", "arguments": "{}"}}], tools)
        self.assertTrue(any("unknown tool" in e for e in errs1))
        # Invalid JSON
        errs2 = proxy.validate_tool_calls([{"function": {"name": "search_files", "arguments": "{bad json"}}], tools)
        self.assertTrue(any("invalid JSON" in e for e in errs2))
        # Missing required + bool instead of int + bad enum + extra field
        errs3 = proxy.validate_tool_calls(
            [{"function": {"name": "search_files", "arguments": '{"limit": true, "mode": "turbo", "extra": 1}'}}],
            tools,
        )
        self.assertTrue(any("missing required field 'pattern'" in e for e in errs3))
        self.assertTrue(any("expected type integer" in e for e in errs3))
        self.assertTrue(any("not in enum" in e for e in errs3))
        self.assertTrue(any("unexpected fields" in e for e in errs3))

    def test_looks_mathematical_prompt_and_sstar_broken_check(self) -> None:
        self.assertTrue(proxy.looks_mathematical_prompt("Compute the remainder when 2^100 is divided by 13."))
        self.assertTrue(proxy.looks_mathematical_prompt("Найди количество способов разбить 10 на сумму 3 слагаемых"))
        self.assertFalse(proxy.looks_mathematical_prompt("Write a poem about autumn leaves in Kyoto."))

        # S* harness fail-safe checks
        self.assertTrue(proxy.is_sstar_harness_broken([{"ok": False, "status": "TIMEOUT", "returncode": 124}, {"ok": False, "status": "TIMEOUT", "returncode": 124}]))
        self.assertTrue(proxy.is_sstar_harness_broken([{"ok": False, "status": "HARNESS_SYNTAX_ERROR", "returncode": 1}]))
        self.assertFalse(proxy.is_sstar_harness_broken([{"ok": True, "status": "PASS", "returncode": 0}, {"ok": False, "status": "FAIL", "returncode": 1}]))


# ---------- Group C: Comprehensive Mock E2E Tests ----------

class TestProxyE2EV40(unittest.TestCase):
    def test_sstar_test_synthesis_and_post_synth_reverify_e2e(self) -> None:
        """2 Python candidates pass import-smoke (no asserts), S* synthesizes distinguishing tests,
        Synth fails S* once, Self-Repair fixes it and re-passes S*!"""
        cand1_code = "```python\ndef clamp(x, lo, hi):\n    return max(lo, min(hi, x + 1))\n```"  # off-by-one bug!
        cand2_code = "```python\ndef clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n```"  # correct!
        sstar_harness = "```python\nfrom cand_impl import clamp\nassert clamp(5, 0, 10) == 5\nassert clamp(-3, 0, 10) == 0\nassert clamp(20, 0, 10) == 10\nprint('SSTAR_OK')\n```"

        def upstream_fn(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            msgs_txt = json.dumps(payload.get("messages") or [])
            if "unit-test synthesizer" in msgs_txt:
                return 200, make_chat_resp(sstar_harness)
            if "Internal precision repair pass" in msgs_txt:
                return 200, make_chat_resp("Fixed:\n" + cand2_code)
            if "Internal synthesis instructions" in msgs_txt:
                # Verify S* matrix was injected into Synthesis!
                assert "S* Synthesized Edge-Case" in msgs_txt
                # Simulate synthesis mistakenly picking buggy cand1 first so Self-Repair runs against S*!
                return 200, make_chat_resp("Draft:\n" + cand1_code)
            if "first_principles" in msgs_txt or "first principles" in msgs_txt:
                return 200, make_chat_resp(cand1_code)
            if "adversarial" in msgs_txt or "subtle traps" in msgs_txt:
                return 200, make_chat_resp(cand2_code)
            return 200, make_chat_resp(cand2_code)

        up = MockUpstream(upstream_fn)
        url = up.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph = ProxyHarness(url, deep_n=2, concurrency=2, verify_code=True)
                ph.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True

                def fake_verify_bundle(bundle: dict[str, Any], force_exec: bool = False) -> dict[str, Any]:
                    # Both candidates have no asserts -> import-smoke PASS
                    return {"lang": "python", "mode": "compile+import-smoke", "ok": True, "status": "PASS", "returncode": 0, "elapsed_ms": 10, "stdout": "", "stderr": ""}

                def fake_verify_harness(bundle: dict[str, Any], harness: str) -> dict[str, Any]:
                    if "x + 1" in bundle["code"]:
                        return {"lang": "python", "mode": "sstar-python", "ok": False, "status": "FAIL", "returncode": 1, "elapsed_ms": 12, "stdout": "", "stderr": "AssertionError: clamp(5,0,10) == 6 != 5"}
                    return {"lang": "python", "mode": "sstar-python", "ok": True, "status": "PASS", "returncode": 0, "elapsed_ms": 11, "stdout": "SSTAR_OK", "stderr": ""}

                ph.cfg.verifier.verify_bundle = fake_verify_bundle  # type: ignore[method-assign]
                ph.cfg.verifier.verify_with_harness = fake_verify_harness  # type: ignore[method-assign]
                ph.start()
                try:
                    st, hdrs, data = ph.request_json(
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "DeepSeek-V4.1-Flash-1214",
                            "reasoning_effort": "xhigh",
                            "messages": [{"role": "user", "content": "Write a Python function clamp(x, lo, hi)."}],
                        },
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs["x-dsv41-self-repair"], "fixed")
                    self.assertEqual(hdrs["x-dsv41-post-verify"], "python:PASS")
                    self.assertIn("min(hi, x)", data["choices"][0]["message"]["content"])
                    self.assertNotIn("x + 1", data["choices"][0]["message"]["content"])
                    self.assertEqual(ph.cfg.stats.sstar_syntheses_run, 1)
                    self.assertEqual(ph.cfg.stats.self_repairs_fixed, 1)
                finally:
                    ph.stop()
        finally:
            up.stop()

    def test_sympy_math_oracle_e2e(self) -> None:
        """Non-code math branches disagree -> SymPy Math Oracle runs & injects verified output into Synthesis."""
        seen_oracle_in_synth = []

        def upstream_fn(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            msgs_txt = json.dumps(payload.get("messages") or [])
            if "symbolic and numerical verification specialist" in msgs_txt:
                return 200, make_chat_resp("```python\nprint(pow(2, 100, 13))\n```")
            if "Internal synthesis instructions" in msgs_txt:
                seen_oracle_in_synth.append("Verified Symbolic/Numeric Computation (Docker SymPy/Python Oracle)" in msgs_txt and "3" in msgs_txt)
                return 200, make_chat_resp("The remainder is \\boxed{3}.")
            if "first principles" in msgs_txt:
                return 200, make_chat_resp("Computing by Fermat's theorem gives \\boxed{9}.")
            return 200, make_chat_resp("Computing directly gives \\boxed{3}.")

        up = MockUpstream(upstream_fn)
        url = up.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph = ProxyHarness(url, deep_n=2, concurrency=2, verify_code=True)
                ph.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph.cfg.verifier.verify_snippet = lambda lang, code, force_exec=False: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "compile+run", "ok": True, "status": "PASS", "returncode": 0, "elapsed_ms": 15, "stdout": "3", "stderr": ""
                }
                ph.start()
                try:
                    st, _, data = ph.request_json(
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "DeepSeek-V4.1-Flash-1214",
                            "reasoning_effort": "xhigh",
                            "messages": [{"role": "user", "content": "Compute the remainder when 2^100 is divided by 13."}],
                        },
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(seen_oracle_in_synth, [True])
                    self.assertEqual(ph.cfg.stats.math_oracles_run, 1)
                    self.assertEqual(ph.cfg.stats.math_oracles_succeeded, 1)
                    self.assertIn("\\boxed{3}", data["choices"][0]["message"]["content"])
                finally:
                    ph.stop()
        finally:
            up.stop()

    def test_self_repair_rollback_to_passing_candidate_and_code_drop_guard(self) -> None:
        """Case 1: Repair fails -> roll back to Docker-PASSING Candidate 1!
        Case 2: No branch passed & Repair drops code -> roll back to synth_resp!"""
        good_c1 = "```python\ndef ok():\n    return 42\nassert ok() == 42\n```"
        bad_c2 = "```python\ndef ok():\n    return 0\nassert ok() == 42\n```"
        bad_synth = "```python\ndef ok():\n    return -1\nassert ok() == 42\n```"
        bad_repair = "```python\ndef ok():\n    return -2\nassert ok() == 42\n```"

        def upstream_case1(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            msgs_txt = json.dumps(payload.get("messages") or [])
            if "Internal precision repair pass" in msgs_txt:
                return 200, make_chat_resp(bad_repair)
            if "Internal synthesis instructions" in msgs_txt:
                return 200, make_chat_resp(bad_synth)
            if "first principles" in msgs_txt:
                return 200, make_chat_resp(good_c1)
            return 200, make_chat_resp(bad_c2)

        up1 = MockUpstream(upstream_case1)
        url1 = up1.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph = ProxyHarness(url1, deep_n=2, concurrency=2, verify_code=True, sstar_enabled=False)
                ph.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True

                def fake_vb(bundle: dict[str, Any], force_exec: bool = False) -> dict[str, Any]:
                    passed = "return 42" in bundle["code"]
                    return {
                        "lang": "python", "mode": "compile+run", "ok": passed,
                        "status": "PASS" if passed else "FAIL",
                        "returncode": 0 if passed else 1, "elapsed_ms": 8,
                        "stdout": "", "stderr": "" if passed else "AssertionError",
                    }

                ph.cfg.verifier.verify_bundle = fake_vb  # type: ignore[method-assign]
                ph.start()
                try:
                    st, hdrs, data = ph.request_json(
                        "POST",
                        "/v1/chat/completions",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Write ok()"}]},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs["x-dsv41-self-repair"], "rollback_candidate")
                    self.assertEqual(hdrs["x-dsv41-post-verify"], "python:PASS")
                    self.assertIn("return 42", data["choices"][0]["message"]["content"])
                    self.assertEqual(ph.cfg.stats.self_repairs_rollbacked, 1)
                finally:
                    ph.stop()
        finally:
            up1.stop()

        # Case 2: No passing branch, and repair drops code completely -> keep synth_resp!
        def upstream_case2(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            msgs_txt = json.dumps(payload.get("messages") or [])
            if "Internal precision repair pass" in msgs_txt:
                return 200, make_chat_resp("Sorry, here is an explanation without any code blocks.")
            if "Internal synthesis instructions" in msgs_txt:
                return 200, make_chat_resp(bad_synth)
            return 200, make_chat_resp(bad_c2)

        up2 = MockUpstream(upstream_case2)
        url2 = up2.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph2 = ProxyHarness(url2, deep_n=2, concurrency=2, verify_code=True, sstar_enabled=False)
                ph2.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph2.cfg.verifier.verify_bundle = lambda b, force_exec=False: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "compile+run", "ok": False, "status": "FAIL", "returncode": 1, "elapsed_ms": 5, "stdout": "", "stderr": "AssertionError"
                }
                ph2.start()
                try:
                    st, hdrs, data = ph2.request_json(
                        "POST",
                        "/v1/chat/completions",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Write ok()"}]},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs["x-dsv41-self-repair"], "rollback_synth")
                    self.assertIn("return -1", data["choices"][0]["message"]["content"])
                finally:
                    ph2.stop()
        finally:
            up2.stop()

    def test_has_tools_code_verify_not_blacked_out_and_tool_schema_repair(self) -> None:
        """1) With tools attached, code answer STILL gets Docker verified & repaired.
        2) With tools attached, invalid tool_calls get caught by <1ms validator and repaired."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "run_sql",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                },
            }
        ]
        # Subtest 1: code response with tools attached
        def up_code_with_tools(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            txt = json.dumps(payload.get("messages") or [])
            if "Internal precision repair pass" in txt:
                return 200, make_chat_resp("```python\ndef f():\n    return 1\nassert f() == 1\n```")
            if "Internal synthesis instructions" in txt:
                return 200, make_chat_resp("```python\ndef f():\n    return 2\nassert f() == 1\n```")
            return 200, make_chat_resp("```python\ndef f():\n    return 2\nassert f() == 1\n```")

        up = MockUpstream(up_code_with_tools)
        url = up.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph = ProxyHarness(url, deep_n=2, concurrency=2, verify_code=True, sstar_enabled=False)
                ph.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph.cfg.verifier.verify_bundle = lambda b, force_exec=False: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "compile+run", "ok": "return 1" in b["code"],
                    "status": "PASS" if "return 1" in b["code"] else "FAIL",
                    "returncode": 0 if "return 1" in b["code"] else 1, "elapsed_ms": 6, "stdout": "", "stderr": "" if "return 1" in b["code"] else "AssertionError"
                }
                ph.start()
                try:
                    st, hdrs, data = ph.request_json(
                        "POST",
                        "/v1/chat/completions",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "tools": tools, "messages": [{"role": "user", "content": "Write python f()"}]},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs["x-dsv41-self-repair"], "fixed")
                    self.assertIn("return 1", data["choices"][0]["message"]["content"])
                finally:
                    ph.stop()
        finally:
            up.stop()

        # Subtest 2: invalid tool_calls -> local schema validator triggers 1 repair pass
        def up_tool_repair(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            txt = json.dumps(payload.get("messages") or [])
            if "Internal tool-call repair" in txt:
                return 200, make_chat_resp(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": '{"query": "SELECT 1"}'}}])
            if "Internal synthesis instructions" in txt:
                # Missing required 'query' field!
                return 200, make_chat_resp(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": "{}"}}])
            return 200, make_chat_resp(None, tool_calls=[{"id": "c1", "type": "function", "function": {"name": "run_sql", "arguments": "{}"}}])

        up2 = MockUpstream(up_tool_repair)
        url2 = up2.start()
        try:
            ph2 = ProxyHarness(url2, deep_n=2, concurrency=2, verify_code=False)
            ph2.start()
            try:
                st, hdrs, data = ph2.request_json(
                    "POST",
                    "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "tools": tools, "messages": [{"role": "user", "content": "Query DB"}]},
                )
                self.assertEqual(st, 200)
                self.assertEqual(hdrs["x-dsv41-post-verify"], "tools:PASS")
                self.assertEqual(hdrs["x-dsv41-self-repair"], "fixed")
                self.assertEqual(ph2.cfg.stats.tool_validations_failed, 1)
                self.assertEqual(ph2.cfg.stats.tool_repairs_fixed, 1)
                args = json.loads(data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
                self.assertEqual(args["query"], "SELECT 1")
            finally:
                ph2.stop()
        finally:
            up2.stop()

    def test_async_wave1_overlap_and_dynamic_thinking_escalation(self) -> None:
        """Wave 1 returns finish_reason=length -> Wave 1 verifies concurrently during Wave 2 AND
        Wave 2 & Synthesis receive escalated thinking_budget (1536->3072, 2560->4096) <= 65536."""
        events: list[tuple[float, str]] = []
        wave2_started = threading.Event()
        w1_verify_started = threading.Event()
        seen_wave2_tb: list[int] = []
        seen_synth_tb: list[int] = []

        def upstream_fn(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            txt = json.dumps(payload.get("messages") or [])
            if "Internal synthesis instructions" in txt:
                seen_synth_tb.append(payload.get("thinking_budget"))
                self.assertLessEqual(payload.get("max_tokens", 0), 65536)
                return 200, make_chat_resp("```python\ndef g():\n    return 7\nassert g() == 7\n```")
            if "alternative angle" in txt:
                # Wave 2!
                seen_wave2_tb.append(payload.get("thinking_budget"))
                wave2_started.set()
                # Wait briefly so background Wave-1 verify thread overlaps with Wave 2 decode
                w1_verify_started.wait(timeout=1.0)
                time.sleep(0.05)
                events.append((time.monotonic(), "wave2_done"))
                return 200, make_chat_resp("```python\ndef g():\n    return 7\nassert g() == 7\n```")
            # Wave 1 hits length!
            return 200, make_chat_resp("```python\ndef g():\n    return 7\nassert g() == 7\n```", finish_reason="length")

        up = MockUpstream(upstream_fn)
        url = up.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph = ProxyHarness(url, deep_n=3, concurrency=2, verify_code=True, sstar_enabled=False)
                ph.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True

                def slow_vb(bundle: dict[str, Any], force_exec: bool = False) -> dict[str, Any]:
                    events.append((time.monotonic(), "verify_start"))
                    w1_verify_started.set()
                    time.sleep(0.02)
                    return {"lang": "python", "mode": "compile+run", "ok": True, "status": "PASS", "returncode": 0, "elapsed_ms": 20, "stdout": "", "stderr": ""}

                ph.cfg.verifier.verify_bundle = slow_vb  # type: ignore[method-assign]
                ph.start()
                try:
                    st, _, _ = ph.request_json(
                        "POST",
                        "/v1/chat/completions",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Write g()"}]},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(seen_wave2_tb, [3072])
                    self.assertEqual(seen_synth_tb, [4096])
                    self.assertEqual(ph.cfg.stats.thinking_escalations, 1)
                    # Verify Wave-1 verify started BEFORE wave2_done (true overlap!)
                    v_starts = [t for t, k in events if k == "verify_start"]
                    w2_done = [t for t, k in events if k == "wave2_done"]
                    self.assertTrue(v_starts and w2_done and min(v_starts) < w2_done[0])
                finally:
                    ph.stop()
        finally:
            up.stop()

    def test_blind_critic_fix_and_kv_prefix_on_chat_and_responses(self) -> None:
        """Max Critic receives FULL original messages/input (KV prefix preserved, NOT blind!)."""
        chat_critic_msgs: list[list[dict[str, Any]]] = []
        resp_critic_reqs: list[dict[str, Any]] = []

        def upstream_fn(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            if path == "/v1/chat/completions":
                msgs = payload.get("messages") or []
                txt = json.dumps(msgs)
                if "adversarial review instructions" in txt:
                    chat_critic_msgs.append(msgs)
                    return 200, make_chat_resp("Critic notes: C1 ok")
                return 200, make_chat_resp(f"Long answer variant {idx} " + ("x" * 450))
            else:
                inp = payload.get("input")
                txt = json.dumps(inp)
                if "adversarial review instructions" in txt:
                    resp_critic_reqs.append(payload)
                    return 200, make_responses_resp("Critic notes: C1 ok")
                return 200, make_responses_resp(f"Long resp variant {idx} " + ("y" * 450))

        up = MockUpstream(upstream_fn)
        url = up.start()
        try:
            ph = ProxyHarness(url, max_n=2, concurrency=2, verify_code=False)
            ph.start()
            try:
                orig_msgs = [
                    {"role": "system", "content": "SYS_PREFIX_0"},
                    {"role": "user", "content": "EARLY_TURN_1"},
                    {"role": "assistant", "content": "EARLY_ANS_1"},
                    {"role": "user", "content": "EARLY_TURN_2"},
                    {"role": "assistant", "content": "EARLY_ANS_2"},
                    {"role": "user", "content": "LATEST_QUESTION"},
                ]
                st1, _, _ = ph.request_json(
                    "POST", "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "max", "messages": orig_msgs},
                )
                self.assertEqual(st1, 200)
                self.assertEqual(len(chat_critic_msgs), 1)
                # First 5 messages MUST be byte-for-byte identical for KV prefix cache reuse!
                self.assertEqual(chat_critic_msgs[0][:5], orig_msgs[:5])
                self.assertTrue(chat_critic_msgs[0][5]["content"].startswith("LATEST_QUESTION"))

                orig_inp = [
                    {"role": "user", "content": [{"type": "input_text", "text": "CODEX_SECRET_TASK_SPEC_XYZ"}]},
                ]
                st2, _, _ = ph.request_json(
                    "POST", "/v1/responses",
                    {
                        "model": "DeepSeek-V4.1-Flash-1214",
                        "reasoning": {"effort": "max"},
                        "instructions": "CUSTOM_CODEX_SYS_INSTRUCTIONS",
                        "input": orig_inp,
                    },
                )
                self.assertEqual(st2, 200)
                self.assertEqual(len(resp_critic_reqs), 1)
                self.assertEqual(resp_critic_reqs[0].get("instructions"), "CUSTOM_CODEX_SYS_INSTRUCTIONS")
                self.assertIn("CODEX_SECRET_TASK_SPEC_XYZ", json.dumps(resp_critic_reqs[0]["input"]))
            finally:
                ph.stop()
        finally:
            up.stop()

    def test_live_thinking_gated_content_streaming_and_sse_invariants(self) -> None:
        """Streaming Chat TTS forwards synthesis & repair reasoning_content LIVE, gates broken content,
        normalizes stream_id, emits role='assistant' ONCE, and includes 'index' on delta.tool_calls."""
        bad_code = "```python\ndef bad():\n    return 1/0\nbad()\n```"
        good_code = "```python\ndef good():\n    return 1\nassert good() == 1\n```"

        def upstream_fn(idx: int, path: str, payload: dict[str, Any], handler: Any) -> Any:
            txt = json.dumps(payload.get("messages") or [])
            if payload.get("stream"):
                if "Internal precision repair pass" in txt:
                    write_mock_chat_sse(
                        handler,
                        [
                            {"role": "assistant", "reasoning_content": "REPAIR_THINK_1 "},
                            {"reasoning_content": "REPAIR_THINK_2"},
                            {"content": good_code},
                        ],
                        usage={"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                        stream_id="chatcmpl-repair-up",
                    )
                    return None
                write_mock_chat_sse(
                    handler,
                    [
                        {"role": "assistant", "reasoning_content": "SYNTH_THINK_1 "},
                        {"reasoning_content": "SYNTH_THINK_2"},
                        {"content": bad_code},
                    ],
                    usage={"prompt_tokens": 80, "completion_tokens": 30, "total_tokens": 110},
                    stream_id="chatcmpl-synth-up",
                )
                return None
            return 200, make_chat_resp(bad_code)

        up = MockUpstream(upstream_fn)
        url = up.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph = ProxyHarness(url, deep_n=2, concurrency=2, verify_code=True, sstar_enabled=False)
                ph.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph.cfg.verifier.verify_bundle = lambda b, force_exec=False: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "compile+run", "ok": "def good" in b["code"],
                    "status": "PASS" if "def good" in b["code"] else "FAIL",
                    "returncode": 0 if "def good" in b["code"] else 1, "elapsed_ms": 5, "stdout": "", "stderr": "" if "def good" in b["code"] else "ZeroDivisionError"
                }
                ph.start()
                try:
                    st, _, raw_sse = ph.request_sse(
                        "/v1/chat/completions",
                        {
                            "model": "DeepSeek-V4.1-Flash-1214",
                            "reasoning_effort": "xhigh",
                            "stream": True,
                            "messages": [{"role": "user", "content": "Write good()"}],
                        },
                    )
                    self.assertEqual(st, 200)
                    self.assertIn("data: [DONE]", raw_sse)
                    chunks = parse_sse_chunks(raw_sse)
                    ids = {c["id"] for c in chunks}
                    # Normalized single consistent stream_id!
                    self.assertEqual(len(ids), 1)
                    # Role emitted at most ONCE!
                    role_count = sum(1 for c in chunks if (c["choices"][0].get("delta") or {}).get("role") == "assistant")
                    self.assertEqual(role_count, 1)
                    # Live thinking streamed from BOTH synth and repair!
                    all_thinking = "".join((c["choices"][0].get("delta") or {}).get("reasoning_content") or "" for c in chunks)
                    self.assertIn("SYNTH_THINK_1 SYNTH_THINK_2", all_thinking)
                    self.assertIn("REPAIR_THINK_1 REPAIR_THINK_2", all_thinking)
                    # Gated content: broken code NEVER leaked; ONLY verified good_code emitted!
                    all_content = "".join((c["choices"][0].get("delta") or {}).get("content") or "" for c in chunks)
                    self.assertNotIn("def bad", all_content)
                    self.assertIn("def good", all_content)
                    # Aggregated usage present in final chunk!
                    self.assertGreater(chunks[-1]["usage"]["total_tokens"], 200)
                finally:
                    ph.stop()
        finally:
            up.stop()

        # Also check delta.tool_calls has `"index": i` on streaming consensus tool calls!
        two_tcs = [
            {"id": "call_a", "type": "function", "function": {"name": "f1", "arguments": '{"a":1}'}},
            {"id": "call_b", "type": "function", "function": {"name": "f2", "arguments": '{"b":2}'}},
        ]
        up_tc = MockUpstream(lambda i, p, pay, h: (200, make_chat_resp(None, tool_calls=two_tcs)))
        url_tc = up_tc.start()
        try:
            ph_tc = ProxyHarness(url_tc, deep_n=2, concurrency=2, verify_code=False)
            ph_tc.start()
            try:
                st, _, raw_sse = ph_tc.request_sse(
                    "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash-1214",
                        "reasoning_effort": "xhigh",
                        "stream": True,
                        "tools": [
                            {"type": "function", "function": {"name": "f1", "parameters": {"type": "object"}}},
                            {"type": "function", "function": {"name": "f2", "parameters": {"type": "object"}}},
                        ],
                        "messages": [{"role": "user", "content": "Call both tools"}],
                    },
                )
                self.assertEqual(st, 200)
                chunks = parse_sse_chunks(raw_sse)
                tc_deltas = [c["choices"][0]["delta"]["tool_calls"] for c in chunks if c["choices"][0]["delta"].get("tool_calls")]
                self.assertEqual(len(tc_deltas), 1)
                self.assertEqual(tc_deltas[0][0]["index"], 0)
                self.assertEqual(tc_deltas[0][1]["index"], 1)
            finally:
                ph_tc.stop()
        finally:
            up_tc.stop()

    def test_responses_streaming_parity_consensus_and_post_synth_repair(self) -> None:
        """Streaming /v1/responses gets: (1) 2/2 consensus fast-return + aggregated usage,
        (2) Post-Synth Docker Verify + Self-Repair + aggregated usage."""
        # Part 1: Consensus fast-return on streaming /v1/responses
        up1 = MockUpstream(lambda i, p, pay, h: (200, make_responses_resp("Paris is the capital of France.", it=100, ot=20)))
        url1 = up1.start()
        try:
            ph1 = ProxyHarness(url1, deep_n=3, concurrency=2, verify_code=False)
            ph1.start()
            try:
                st, _, raw_sse = ph1.request_sse(
                    "/v1/responses",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning": {"effort": "xhigh"}, "stream": True, "input": "Capital of France?"},
                )
                self.assertEqual(st, 200)
                # Only 2 branches ran (NO wave 2, NO synthesis!)
                self.assertEqual(len(up1.requests), 2)
                self.assertIn("event: response.created", raw_sse)
                self.assertIn("event: response.output_text.delta", raw_sse)
                self.assertIn("event: response.completed", raw_sse)
                evs = parse_sse_chunks(raw_sse)
                completed = [e for e in evs if e.get("type") == "response.completed"][-1]
                self.assertEqual(completed["response"]["usage"]["input_tokens"], 200)
                self.assertEqual(completed["response"]["usage"]["output_tokens"], 40)
            finally:
                ph1.stop()
        finally:
            up1.stop()

        # Part 2: Post-Synth Verify & Self-Repair on streaming /v1/responses!
        def up_resp_code(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            txt = json.dumps(payload.get("input"))
            if "Internal precision repair pass" in txt:
                return 200, make_responses_resp("```python\ndef solve():\n    return 99\nassert solve() == 99\n```", it=80, ot=30)
            if "Internal synthesis instructions" in txt:
                return 200, make_responses_resp("```python\ndef solve():\n    return 0\nassert solve() == 99\n```", it=90, ot=25)
            return 200, make_responses_resp("```python\ndef solve():\n    return 0\nassert solve() == 99\n```", it=50, ot=15)

        up2 = MockUpstream(up_resp_code)
        url2 = up2.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph2 = ProxyHarness(url2, deep_n=2, concurrency=2, verify_code=True, sstar_enabled=False)
                ph2.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph2.cfg.verifier.verify_bundle = lambda b, force_exec=False: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "compile+run", "ok": "return 99" in b["code"],
                    "status": "PASS" if "return 99" in b["code"] else "FAIL",
                    "returncode": 0 if "return 99" in b["code"] else 1, "elapsed_ms": 7, "stdout": "", "stderr": "" if "return 99" in b["code"] else "AssertionError"
                }
                ph2.start()
                try:
                    st, _, raw_sse = ph2.request_sse(
                        "/v1/responses",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning": {"effort": "xhigh"}, "stream": True, "input": "Write solve()"},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(ph2.cfg.stats.self_repairs_fixed, 1)
                    evs = parse_sse_chunks(raw_sse)
                    deltas = [e["delta"] for e in evs if e.get("type") == "response.output_text.delta"]
                    self.assertIn("return 99", "".join(deltas))
                    completed = [e for e in evs if e.get("type") == "response.completed"][-1]
                    # 2 branches (50+50) + synth (90) + repair (80) = 270 input_tokens
                    self.assertEqual(completed["response"]["usage"]["input_tokens"], 270)
                finally:
                    ph2.stop()
        finally:
            up2.stop()

    def test_sse_keepalive_and_client_disconnect_cancellation(self) -> None:
        """1) Keepalive writes `: dsv41-deep-working` while waiting.
        2) Closing client socket cancels RequestCancel & aborts upstream socket promptly."""
        release_upstream = threading.Event()
        upstream_entered = threading.Event()
        upstream_aborted = threading.Event()

        def slow_upstream(idx: int, path: str, payload: dict[str, Any], handler: Any) -> Any:
            upstream_entered.set()
            # Wait in short steps, detecting if peer closed our connection
            for _ in range(100):
                if release_upstream.is_set():
                    return 200, make_chat_resp("done")
                try:
                    sock = handler.connection
                    data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                    if data == b"":
                        upstream_aborted.set()
                        return None
                except BlockingIOError:
                    pass
                except OSError:
                    upstream_aborted.set()
                    return None
                time.sleep(0.02)
            return 200, make_chat_resp("timeout_fallback")

        up = MockUpstream(slow_upstream)
        url = up.start()
        try:
            ph = ProxyHarness(url, deep_n=2, concurrency=1, verify_code=False, sse_keepalive_s=0.05)
            ph.start()
            try:
                # Test 1: Keepalive heartbeat emitted during wait
                def release_soon() -> None:
                    upstream_entered.wait(timeout=2.0)
                    time.sleep(0.14)
                    release_upstream.set()

                t_rel = threading.Thread(target=release_soon, daemon=True)
                t_rel.start()
                st, _, raw_sse = ph.request_sse(
                    "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "stream": True, "messages": [{"role": "user", "content": "slow"}]},
                )
                t_rel.join(timeout=2.0)
                self.assertEqual(st, 200)
                self.assertIn(": dsv41-deep-working", raw_sse)

                # Test 2: Client disconnects mid-flight -> upstream socket closed & cancelled_requests incremented!
                release_upstream.clear()
                upstream_entered.clear()
                upstream_aborted.clear()
                conn = http.client.HTTPConnection("127.0.0.1", ph.port, timeout=5.0)
                body = json.dumps({
                    "model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "stream": True,
                    "messages": [{"role": "user", "content": "cancel me"}],
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
                resp = conn.getresponse()
                # Read first progress line then abruptly close client socket (both resp and conn)!
                _ = resp.readline()
                upstream_entered.wait(timeout=2.0)
                resp.close()
                conn.close()

                self.assertTrue(upstream_aborted.wait(timeout=2.0), "Upstream socket was not aborted on client disconnect!")
                time.sleep(0.08)
                self.assertGreaterEqual(ph.cfg.stats.cancelled_requests, 1)
            finally:
                release_upstream.set()
                ph.stop()
        finally:
            up.stop()

    def test_grammar_fallback_in_passthrough_and_stream_sse(self) -> None:
        """relax_tools_for_grammar_limit triggers in BOTH _passthrough AND _stream_upstream_sse!"""
        def up_grammar(idx: int, path: str, payload: dict[str, Any], handler: Any) -> Any:
            tools = payload.get("tools") or []
            has_strict = any((t.get("function") or {}).get("strict") for t in tools)
            if has_strict or payload.get("tool_choice") == "required":
                return 400, {"error": {"message": "A grammar may be at most 512 KiB", "type": "invalid_request_error"}}
            if payload.get("stream"):
                write_mock_chat_sse(handler, [{"role": "assistant", "content": "RELAXED_STREAM_OK"}])
                return None
            return 200, make_chat_resp("RELAXED_OK")

        up = MockUpstream(up_grammar)
        url = up.start()
        try:
            ph = ProxyHarness(url, deep_n=2, concurrency=2, verify_code=False)
            ph.start()
            try:
                strict_tools = [{"type": "function", "function": {"name": "t1", "strict": True, "parameters": {"type": "object"}}}]
                # 1) Passthrough (medium effort) hits 400 grammar limit -> relaxes & succeeds!
                st, _, data = ph.request_json(
                    "POST", "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "medium", "tools": strict_tools, "tool_choice": "required", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(st, 200)
                self.assertEqual(data["choices"][0]["message"]["content"], "RELAXED_OK")
                self.assertEqual(ph.cfg.stats.grammar_fallbacks, 1)

                # 2) Streaming passthrough ALSO relaxes & succeeds!
                st_s, _, raw_s = ph.request_sse(
                    "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "medium", "stream": True, "tools": strict_tools, "tool_choice": "required", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(st_s, 200)
                self.assertIn("RELAXED_STREAM_OK", raw_s)
                self.assertEqual(ph.cfg.stats.grammar_fallbacks, 2)
            finally:
                ph.stop()
        finally:
            up.stop()

    def test_param_bugs_zero_temp_zero_tb_max_completion_tokens_dynamic_seeds(self) -> None:
        """Check temperature==0, thinking_budget==0, max_completion_tokens, dynamic vs fixed seeds."""
        up = MockUpstream(lambda i, p, pay, h: (200, make_chat_resp(f"variant {i} " + ("z" * 650))))
        url = up.start()
        try:
            ph = ProxyHarness(url, deep_n=2, concurrency=1, verify_code=False)
            ph.start()
            try:
                # Call 1: temperature=0, thinking_budget=0, max_completion_tokens=1024, no seed
                st, _, _ = ph.request_json(
                    "POST", "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash-1214",
                        "reasoning_effort": "xhigh",
                        "temperature": 0,
                        "thinking_budget": 0,
                        "max_completion_tokens": 1024,
                        "messages": [{"role": "user", "content": "Test zero params"}],
                    },
                )
                self.assertEqual(st, 200)
                # Branches & synth all kept thinking_budget == 0 and dropped max_completion_tokens!
                self.assertEqual(len(up.requests), 3)
                for r in up.requests:
                    self.assertEqual(r["payload"]["thinking_budget"], 0)
                    self.assertNotIn("max_completion_tokens", r["payload"])
                    self.assertIn("max_tokens", r["payload"])
                # Synth kept temperature == 0.0 (NOT 0.25!)
                self.assertEqual(up.requests[-1]["payload"]["temperature"], 0.0)
                seeds_run1 = [r["payload"]["seed"] for r in up.requests]

                # Call 2: identical request without seed -> dynamic per-request seed offsets differ!
                up.requests.clear()
                st2, _, _ = ph.request_json(
                    "POST", "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Test dynamic seed"}]},
                )
                self.assertEqual(st2, 200)
                seeds_run2 = [r["payload"]["seed"] for r in up.requests]
                self.assertNotEqual(seeds_run1, seeds_run2)

                # Call 3 & 4: explicit caller seed=42 -> deterministic identical seeds!
                up.requests.clear()
                ph.request_json("POST", "/v1/chat/completions", {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "seed": 42, "messages": [{"role": "user", "content": "Det 1"}]})
                det1 = [r["payload"]["seed"] for r in up.requests]
                up.requests.clear()
                ph.request_json("POST", "/v1/chat/completions", {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "seed": 42, "messages": [{"role": "user", "content": "Det 2"}]})
                det2 = [r["payload"]["seed"] for r in up.requests]
                self.assertEqual(det1, det2)
            finally:
                ph.stop()
        finally:
            up.stop()

    def test_health_2s_timeout_quiet_logs_and_models_503_cached(self) -> None:
        """/health uses 2.0s timeout + quiet logs; /v1/models returns 503 when upstream down (2s cached)."""
        up = MockUpstream(health_ok=True)
        url = up.start()
        try:
            ph = ProxyHarness(url, verify_code=False, health_timeout_s=2.0, health_cache_ttl_s=2.0)
            self.assertEqual(ph.cfg.health_timeout_s, 2.0)
            ph.start()
            try:
                # /health OK & quiet stderr log
                buf = io.StringIO()
                with mock.patch.object(sys, "stderr", buf):
                    st_h, _, h_obj = ph.request_json("GET", "/health")
                    self.assertEqual(st_h, 200)
                    self.assertEqual(h_obj["version"], "4.0.0")
                    self.assertEqual(buf.getvalue(), "")

                # /v1/models uses 2s cache (should NOT re-hit upstream /health immediately!)
                calls_before = up.health_calls
                st_m, _, m_obj = ph.request_json("GET", "/v1/models")
                self.assertEqual(st_m, 200)
                self.assertEqual(m_obj["data"][0]["id"], "DeepSeek-V4.1-Flash-1214")
                self.assertEqual(up.health_calls, calls_before)

                # Flip upstream health DOWN and expire cache -> /v1/models MUST return 503!
                up.health_ok = False
                ph.cfg._health_cache_ts = 0.0
                st_m2, _, err_m2 = ph.request_json("GET", "/v1/models")
                self.assertEqual(st_m2, 503)
                self.assertIn("unavailable", err_m2["error"]["message"].lower())

                # /health also returns 503
                st_h2, _, h_obj2 = ph.request_json("GET", "/health")
                self.assertEqual(st_h2, 503)
                self.assertEqual(h_obj2["status"], "upstream_unavailable")
            finally:
                ph.stop()
        finally:
            up.stop()

    def test_sse_error_event_when_upstream_fails_after_sse_opened(self) -> None:
        """If branch/synth returns 500 AFTER sse_opened=True, emit SSE error + [DONE] (never silent truncation)."""
        def up_fail_branch2(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            if idx == 0:
                return 200, make_chat_resp("Branch 1 ok " + "a" * 700)
            return 500, {"error": {"message": "GPU OOM"}}

        up = MockUpstream(up_fail_branch2)
        url = up.start()
        try:
            ph = ProxyHarness(url, deep_n=2, concurrency=1, verify_code=False)
            ph.start()
            try:
                st, _, raw_sse = ph.request_sse(
                    "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(st, 200)
                self.assertIn("GPU OOM", raw_sse)
                self.assertIn("data: [DONE]", raw_sse)
            finally:
                ph.stop()
        finally:
            up.stop()

    def test_failure_triggered_diagnostic_tts_e2e(self) -> None:
        """Error mid_tool turn escalates to N=2 diagnostic TTS using root_cause & alternative_hypothesis lenses,
        while clean mid_tool turn passes through at medium effort."""
        up = MockUpstream(lambda i, p, pay, h: (200, make_chat_resp(f"diag step {i} " + "d" * 650)))
        url = up.start()
        try:
            ph = ProxyHarness(url, deep_n=3, max_n=4, concurrency=2, verify_code=False)
            ph.start()
            try:
                tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
                # Clean mid-tool turn on Max -> passthrough medium (1 upstream request!)
                st1, _, _ = ph.request_json(
                    "POST", "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash-1214",
                        "reasoning_effort": "max",
                        "tools": tools,
                        "messages": [
                            {"role": "user", "content": "Run tests"},
                            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                            {"role": "tool", "tool_call_id": "1", "content": "All 10 tests passed (exit code 0)"},
                        ],
                    },
                )
                self.assertEqual(st1, 200)
                self.assertEqual(len(up.requests), 1)
                self.assertEqual(up.requests[0]["payload"]["reasoning_effort"], "medium")

                # Error mid-tool turn on Max -> N=2 diagnostic TTS (2 branches + 1 synth = 3 requests, NOT 4+critic+synth!)
                up.requests.clear()
                st2, _, _ = ph.request_json(
                    "POST", "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash-1214",
                        "reasoning_effort": "max",
                        "tools": tools,
                        "messages": [
                            {"role": "user", "content": "Run tests"},
                            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                            {"role": "tool", "tool_call_id": "1", "content": "Traceback (most recent call last):\nAssertionError: boom"},
                        ],
                    },
                )
                self.assertEqual(st2, 200)
                self.assertEqual(len(up.requests), 3)
                self.assertEqual(ph.cfg.stats.diagnostic_tts_total, 1)
                all_branch_txt = json.dumps([r["payload"]["messages"] for r in up.requests[:2]])
                self.assertIn("Isolate the exact root cause", all_branch_txt)
                self.assertIn("Challenge the first obvious explanation", all_branch_txt)
                # Also verify KV prefix was preserved (orig user message untouched, lens appended as new trailing user msg!)
                self.assertEqual(up.requests[0]["payload"]["messages"][0]["content"], "Run tests")
                self.assertEqual(up.requests[0]["payload"]["messages"][-1]["role"], "user")
            finally:
                ph.stop()
        finally:
            up.stop()

    def test_sstar_broken_harness_failsafe_and_import_unavailable_no_false_repair(self) -> None:
        """1) Broken/timeout S* harness is cleanly ignored without penalizing valid candidates.
        2) Missing 3rd-party module (IMPORT_UNAVAILABLE) NEVER triggers false Self-Repair."""
        cand1 = "```python\ndef mul(a, b):\n    return a * b\n```"
        cand2 = "```python\ndef mul(a, b):\n    res = 0\n    return a * b\n```"

        def up_broken_sstar(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            txt = json.dumps(payload.get("messages") or [])
            if "unit-test synthesizer" in txt:
                return 200, make_chat_resp("```python\ndef broken_syntax(:\n    pass\n```")
            if "Internal synthesis instructions" in txt:
                # Broken harness MUST NOT be injected into synthesis!
                assert "S* Synthesized Edge-Case" not in txt
                return 200, make_chat_resp(cand1)
            return 200, make_chat_resp(cand1 if idx == 0 else cand2)

        up1 = MockUpstream(up_broken_sstar)
        url1 = up1.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph1 = ProxyHarness(url1, deep_n=2, concurrency=2, verify_code=True)
                ph1.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph1.cfg.verifier.verify_bundle = lambda b, force_exec=False: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "compile+import-smoke", "ok": True, "status": "PASS", "returncode": 0, "elapsed_ms": 6, "stdout": "", "stderr": ""
                }
                ph1.cfg.verifier.verify_with_harness = lambda b, h: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "sstar-python", "ok": False, "status": "HARNESS_SYNTAX_ERROR", "returncode": 1, "elapsed_ms": 5, "stdout": "", "stderr": "SyntaxError"
                }
                ph1.start()
                try:
                    st, hdrs, _ = ph1.request_json(
                        "POST", "/v1/chat/completions",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Write mul(a, b)"}]},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs["x-dsv41-self-repair"], "none")
                    self.assertEqual(ph1.cfg.stats.sstar_syntheses_run, 0)
                    self.assertEqual(ph1.cfg.stats.self_repairs_triggered, 0)
                finally:
                    ph1.stop()
        finally:
            up1.stop()

        # Subtest 2: Missing 3rd-party package (IMPORT_UNAVAILABLE) -> ZERO false Self-Repair!
        code_3p = "```python\nimport non_existent_pkg_xyz\ndef serve():\n    return non_existent_pkg_xyz.run()\n```"
        up2 = MockUpstream(lambda i, p, pay, h: (200, make_chat_resp(code_3p)))
        url2 = up2.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph2 = ProxyHarness(url2, deep_n=2, concurrency=2, verify_code=True)
                ph2.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph2.cfg.verifier._run_docker = lambda **kw: (  # type: ignore[method-assign]
                    1, proxy.PY_COMPILED_SENTINEL, "ModuleNotFoundError: No module named 'non_existent_pkg_xyz'", 12, False
                )
                ph2.start()
                try:
                    st, hdrs, _ = ph2.request_json(
                        "POST", "/v1/chat/completions",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Write serve()"}]},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs["x-dsv41-post-verify"], "python:IMPORT_UNAVAILABLE")
                    self.assertEqual(hdrs["x-dsv41-self-repair"], "none")
                    self.assertEqual(ph2.cfg.stats.self_repairs_triggered, 0)
                    self.assertEqual(ph2.cfg.stats.verifications_failed, 0)
                finally:
                    ph2.stop()
        finally:
            up2.stop()

    def test_max_dynamic_thinking_escalation_e2e(self) -> None:
        """Max: Wave 1 length hit escalates Wave 2 thinking_budget 2560->4096 and Synthesis 4096->6144 <= 65536."""
        w2_tbs: list[int] = []
        synth_tbs: list[int] = []

        def up_max_esc(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            txt = json.dumps(payload.get("messages") or [])
            if "adversarial review instructions" in txt:
                return 200, make_chat_resp("Critic ok")
            if "Internal synthesis instructions" in txt:
                synth_tbs.append(payload.get("thinking_budget"))
                return 200, make_chat_resp("Final Max answer")
            if "alternative angle" in txt or "stress-testing boundary" in txt:
                w2_tbs.append(payload.get("thinking_budget"))
                return 200, make_chat_resp(f"Wave2 answer {idx} " + "w" * 500)
            return 200, make_chat_resp(f"Wave1 truncated {idx} " + "q" * 500, finish_reason="length")

        up = MockUpstream(up_max_esc)
        url = up.start()
        try:
            ph = ProxyHarness(url, max_n=4, concurrency=2, verify_code=False)
            ph.start()
            try:
                st, _, _ = ph.request_json(
                    "POST", "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "max", "messages": [{"role": "user", "content": "Hard essay"}]},
                )
                self.assertEqual(st, 200)
                self.assertEqual(w2_tbs, [4096, 4096])
                self.assertEqual(synth_tbs, [6144])
            finally:
                ph.stop()
        finally:
            up.stop()

    def test_responses_rollback_and_function_call_sse_e2e(self) -> None:
        """1) /v1/responses streaming Self-Repair rollback to passing candidate.
        2) /v1/responses streaming function_call SSE emits arguments.delta/done + completed."""
        good_py = "```python\ndef ok():\n    return 10\nassert ok() == 10\n```"
        bad_py = "```python\ndef ok():\n    return 0\nassert ok() == 10\n```"

        def up_resp_rb(idx: int, path: str, payload: dict[str, Any], _h: Any) -> tuple[int, dict[str, Any]]:
            txt = json.dumps(payload.get("input"))
            if "Internal precision repair pass" in txt:
                return 200, make_responses_resp(bad_py)
            if "Internal synthesis instructions" in txt:
                return 200, make_responses_resp(bad_py)
            if "first principles" in txt:
                return 200, make_responses_resp(good_py)
            return 200, make_responses_resp(bad_py)

        up1 = MockUpstream(up_resp_rb)
        url1 = up1.start()
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/docker"):
                ph1 = ProxyHarness(url1, deep_n=2, concurrency=2, verify_code=True, sstar_enabled=False)
                ph1.cfg.verifier._img_cache["local/pytorch:26.07-py3"] = True
                ph1.cfg.verifier.verify_bundle = lambda b, force_exec=False: {  # type: ignore[method-assign]
                    "lang": "python", "mode": "compile+run", "ok": "return 10" in b["code"],
                    "status": "PASS" if "return 10" in b["code"] else "FAIL",
                    "returncode": 0 if "return 10" in b["code"] else 1, "elapsed_ms": 5, "stdout": "", "stderr": "" if "return 10" in b["code"] else "AssertionError"
                }
                ph1.start()
                try:
                    st, _, raw_sse = ph1.request_sse(
                        "/v1/responses",
                        {"model": "DeepSeek-V4.1-Flash-1214", "reasoning": {"effort": "xhigh"}, "stream": True, "input": "Write ok()"},
                    )
                    self.assertEqual(st, 200)
                    self.assertEqual(ph1.cfg.stats.self_repairs_rollbacked, 1)
                    self.assertIn("return 10", raw_sse)
                finally:
                    ph1.stop()
        finally:
            up1.stop()

        # Subtest 2: /v1/responses streaming function_call events
        fcs = [{"name": "get_weather", "arguments": '{"city":"Tokyo"}'}]
        up2 = MockUpstream(lambda i, p, pay, h: (200, make_responses_resp(None, function_calls=fcs)))
        url2 = up2.start()
        try:
            ph2 = ProxyHarness(url2, deep_n=2, concurrency=2, verify_code=False)
            ph2.start()
            try:
                st, _, raw_sse = ph2.request_sse(
                    "/v1/responses",
                    {
                        "model": "DeepSeek-V4.1-Flash-1214",
                        "reasoning": {"effort": "xhigh"},
                        "stream": True,
                        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
                        "input": "Weather in Tokyo?",
                    },
                )
                self.assertEqual(st, 200)
                self.assertIn("event: response.function_call_arguments.delta", raw_sse)
                self.assertIn("event: response.function_call_arguments.done", raw_sse)
                self.assertIn("event: response.completed", raw_sse)
                self.assertIn("Tokyo", raw_sse)
            finally:
                ph2.stop()
        finally:
            up2.stop()

    def test_stream_upstream_sse_grammar_fallback_and_no_dup_role(self) -> None:
        """Direct _stream_upstream_sse on streaming prose TTS handles grammar 400 fallback,
        normalizes stream_id, and suppresses duplicate role='assistant'."""
        def up_fn(idx: int, path: str, payload: dict[str, Any], handler: Any) -> Any:
            if payload.get("stream"):
                write_mock_chat_sse(
                    handler,
                    [
                        {"role": "assistant"},
                        {"content": "Prose part 1 "},
                        {"content": "part 2"},
                    ],
                    stream_id="chatcmpl-different-up",
                )
                return None
            return 200, make_chat_resp(f"Long prose branch {idx} " + "p" * 650)

        up = MockUpstream(up_fn)
        url = up.start()
        try:
            ph = ProxyHarness(url, deep_n=2, concurrency=2, verify_code=False)
            ph.start()
            try:
                st, _, raw_sse = ph.request_sse(
                    "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "stream": True, "messages": [{"role": "user", "content": "Explain history of sailing."}]},
                )
                self.assertEqual(st, 200)
                chunks = parse_sse_chunks(raw_sse)
                # Every chunk (progress + upstream prose) has ONE consistent stream_id
                self.assertEqual(len({c["id"] for c in chunks}), 1)
                # role='assistant' appears EXACTLY ONCE (duplicate from upstream stripped!)
                role_count = sum(1 for c in chunks if (c["choices"][0].get("delta") or {}).get("role") == "assistant")
                self.assertEqual(role_count, 1)
                content = "".join((c["choices"][0].get("delta") or {}).get("content") or "" for c in chunks)
                self.assertEqual(content, "Prose part 1 part 2")
            finally:
                ph.stop()
        finally:
            up.stop()

        # Also verify grammar 400 fallback inside _stream_chat_synthesis_gated AND _passthrough mid-SSE drop guard!
        def up_gated_grammar(idx: int, path: str, payload: dict[str, Any], handler: Any) -> Any:
            if payload.get("stream"):
                tools = payload.get("tools") or []
                if any((t.get("function") or {}).get("strict") for t in tools):
                    return 400, {"error": {"message": "A grammar may be at most 512 KiB"}}
                write_mock_chat_sse(
                    handler,
                    [{"role": "assistant", "reasoning_content": "THINK"}, {"content": "GATED_GRAMMAR_RELAXED"}],
                    usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                )
                return None
            return 200, make_chat_resp(f"Branch {idx} " + "m" * 650)

        up2 = MockUpstream(up_gated_grammar)
        url2 = up2.start()
        try:
            ph2 = ProxyHarness(url2, deep_n=2, concurrency=2, verify_code=False)
            ph2.start()
            try:
                strict_tools = [{"type": "function", "function": {"name": "t1", "strict": True, "parameters": {"type": "object"}}}]
                st2, _, raw_sse2 = ph2.request_sse(
                    "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "xhigh", "stream": True, "tools": strict_tools, "messages": [{"role": "user", "content": "Answer in prose"}]},
                )
                self.assertEqual(st2, 200)
                self.assertIn("GATED_GRAMMAR_RELAXED", raw_sse2)
                self.assertGreaterEqual(ph2.cfg.stats.grammar_fallbacks, 1)
            finally:
                ph2.stop()
        finally:
            up2.stop()

    def test_passthrough_mid_sse_exception_never_writes_http502_into_body(self) -> None:
        """If upstream drops/raises mid-SSE during _passthrough AFTER headers sent, NEVER emit raw HTTP/1.1 502 headers."""
        def up_broken_sse(idx: int, path: str, payload: dict[str, Any], handler: Any) -> Any:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            # Send valid chunk then malformed chunk size to trigger http.client.IncompleteRead mid-stream!
            chunk = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
            handler.wfile.write(b"ZZZZ_BAD_CHUNK\r\n")
            handler.wfile.flush()
            return None

        up = MockUpstream(up_broken_sse)
        url = up.start()
        try:
            ph = ProxyHarness(url, verify_code=False)
            ph.start()
            try:
                st, _, raw_sse = ph.request_sse(
                    "/v1/chat/completions",
                    {"model": "DeepSeek-V4.1-Flash-1214", "reasoning_effort": "medium", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(st, 200)
                self.assertIn("partial", raw_sse)
                self.assertNotIn("HTTP/1.1 502", raw_sse)
                self.assertIn("data: [DONE]", raw_sse)
            finally:
                ph.stop()
        finally:
            up.stop()


if __name__ == "__main__":
    unittest.main()
