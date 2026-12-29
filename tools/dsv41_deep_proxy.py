#!/usr/bin/env python3
"""
dsv41-deep v4.0.0: Max-IQ Effort-Aware Test-Time Scaling ("Neon-mode") + Execution-in-the-Loop
Sandbox Verification, S* Test Synthesis, SymPy Math Oracle, Self-Repair Rollback & Live-Thinking
Gated-Content Streaming OpenAI-compatible proxy for DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark.

Endpoints supported:
  - /v1/chat/completions  (dsh web, Pult, OpenAI Chat clients, streaming & non-streaming)
  - /v1/responses         (Codex CLI/App, OpenAI Responses clients, streaming & non-streaming)
  - /v1/models            (503 when upstream /health is down, 2s cached)
  - /health               (2.0s upstream probe, quiet access logs)

Effort routing on native model (DeepSeek-V4.1-Flash-1214):
  - none / minimal / low / medium -> passthrough T=1 (random u32 seed if absent)
  - high                          -> passthrough Looped v2 T=3 -> FAST_T1
  - xhigh (clean mid-tool turn)   -> passthrough medium T=1 (fast DeepSWE step)
  - max   (clean mid-tool turn)   -> passthrough medium T=1 (fast DeepSWE step)
  - xhigh/max (error mid-tool)    -> Failure-Triggered Diagnostic TTS (N=2: root_cause vs alternative_hypothesis)
  - xhigh (fresh turn)            -> Neon-Mode Deep (N=3, C=2 wave-parallel, async Wave-1 verify overlap,
                                     canonical consensus, S* test synthesis, SymPy math oracle,
                                     Docker verify + Post-Synth Self-Repair w/ rollback + live-thinking gated SSE)
  - max   (fresh turn)            -> Neon-Mode Max (N=4, C=2 wave-parallel, smart 2/2 factual consensus,
                                     S* test synthesis, SymPy math oracle, KV-preserving Critic,
                                     Docker verify + Post-Synth Self-Repair w/ rollback + live-thinking gated SSE)
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import fractions
import http.client
import http.server
import json
import os
import random
import re
import secrets
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import Any

VERSION = "4.0.0"
MAX_TOKENS = 65536
STDLIB_MODULES: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset())

DEEP_LENSES = [
    (
        "first_principles",
        0.40,
        101,
        "Solve this rigorously from first principles. Verify every step, formula, edge case, type, and invariant carefully before finalizing your answer.",
    ),
    (
        "adversarial_edge",
        0.70,
        202,
        "Independently derive a solution while actively looking for subtle traps, hidden constraints, failure modes, race conditions, security flaws, or off-by-one errors.",
    ),
    (
        "alternative_minimal",
        0.55,
        303,
        "Approach the problem from an alternative angle or architecture, cross-check all assumptions, and produce a clean, verified solution.",
    ),
    (
        "deep_verification",
        0.65,
        404,
        "Independently work through the problem from scratch, explicitly stress-testing boundary inputs and counterexamples before concluding.",
    ),
]

DIAGNOSTIC_LENSES = [
    (
        "root_cause",
        0.35,
        501,
        "Isolate the exact root cause of the tool/test failure above. Trace the failing line, state, and invariant carefully, then choose the highest-signal diagnostic or fix step.",
    ),
    (
        "alternative_hypothesis",
        0.65,
        502,
        "Challenge the first obvious explanation for the failure above. Consider alternative root causes (environment, stale state, wrong assumption, upstream caller, or edge-case input) and propose the strongest next step.",
    ),
]

SYNTHESIS_SYSTEM = (
    "You are the final verification and synthesis pass for an expert engineering system. "
    "You are given the user's request, multiple independent candidate solutions, and (when available) "
    "real compiler/runtime/test/symbolic-oracle output from an isolated execution sandbox. "
    "Your job:\n"
    "1. Critically compare every candidate: find bugs, contradictions, math/logic slips, missing edge cases, or unsafe assumptions.\n"
    "2. Trust real compiler/sandbox/oracle outputs strictly over speculation: fix every compiler error, warning, sanitizer error, or runtime failure observed in the sandbox.\n"
    "3. Where candidates disagree, re-derive the exact truth from first principles.\n"
    "4. Produce ONE authoritative, complete, directly usable final response in the exact language of the user's request.\n"
    "Do NOT mention 'Candidate 1/2/3' or internal synthesis scaffolding unless the user asked for a comparison. "
    "Just output the single strongest, verified answer."
)

CRITIC_SYSTEM = (
    "You are an adversarial technical reviewer. Inspect the candidate solutions and any sandbox compiler/test/oracle results "
    "for the user's request. List concrete bugs, compiler/runtime/sanitizer failures, edge-case failures, math errors, "
    "security issues, schema errors, contradictions between candidates, and which elements are verified correct. Be terse and precise."
)

TOOL_SYNTHESIS_SYSTEM = (
    "You are the final decision and verification pass for an agent with tools. "
    "Review the candidate reasoning/tool-call proposals and any schema validation notes below for the user's request. "
    "Catch wrong arguments, missing required parameters, invalid JSON, unsafe assumptions, or better next steps, "
    "and emit the single best next tool call(s) or final response."
)

SELF_REPAIR_SYSTEM = (
    "You are a precision code-repair pass. The previous answer contained code that failed compilation, sanitizer checks, "
    "or test execution inside an isolated verification sandbox. Fix every reported error while "
    "preserving the full solution, structure, and language of the user's request. "
    "Output the complete, corrected final answer directly without mentioning the sandbox or internal repair pass."
)

TOOL_REPAIR_SYSTEM = (
    "You are a precision tool-call repair pass. The previous tool call(s) failed JSON Schema validation. "
    "Fix every invalid tool name, malformed JSON argument, missing required field, or type mismatch and emit valid tool call(s)."
)

SSTAR_TEST_SYSTEM = (
    "You are a concise, deterministic unit-test synthesizer. Given a programming task and two candidate implementations, "
    "write a compact, deterministic test harness that checks core requirements, tricky edge cases, and specifically "
    "distinguishes behavioral differences between Candidate 1 and Candidate 2. "
    "Output ONLY a single fenced code block in the requested language. No network, no external files, no user input, fast (<2s)."
)

MATH_ORACLE_SYSTEM = (
    "You are a symbolic and numerical verification specialist. Given a mathematical/combinatorial/algorithmic question "
    "where candidate answers disagreed, write a short, self-contained Python script using sympy, mpmath, fractions, math, "
    "numpy, or scipy that independently computes and prints the exact verified final answer. "
    "Output ONLY a single ```python``` code block. No user input, no network, fast (<4s)."
)


class Stats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.passthrough_total = 0
        self.deep_total = 0
        self.max_total = 0
        self.diagnostic_tts_total = 0
        self.responses_tts_total = 0
        self.grammar_fallbacks = 0
        self.effort_xhigh_total = 0
        self.effort_max_total = 0
        self.consensus_shortcuts = 0
        self.max_factual_consensus_shortcuts = 0
        self.thinking_escalations = 0
        self.verifications_run = 0
        self.verifications_passed = 0
        self.verifications_failed = 0
        self.verifications_soft_skipped = 0
        self.sstar_syntheses_run = 0
        self.math_oracles_run = 0
        self.math_oracles_succeeded = 0
        self.tool_validations_failed = 0
        self.tool_repairs_fixed = 0
        self.post_synth_checks = 0
        self.self_repairs_triggered = 0
        self.self_repairs_fixed = 0
        self.self_repairs_rollbacked = 0
        self.cancelled_requests = 0
        self.errors_total = 0
        self.started_at = time.time()

    def inc(self, field: str, n: int = 1) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + n)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": VERSION,
                "uptime_s": round(time.time() - self.started_at, 1),
                "requests_total": self.requests_total,
                "passthrough_total": self.passthrough_total,
                "deep_total": self.deep_total,
                "max_total": self.max_total,
                "diagnostic_tts_total": self.diagnostic_tts_total,
                "responses_tts_total": self.responses_tts_total,
                "grammar_fallbacks": self.grammar_fallbacks,
                "effort_xhigh_total": self.effort_xhigh_total,
                "effort_max_total": self.effort_max_total,
                "consensus_shortcuts": self.consensus_shortcuts,
                "max_factual_consensus_shortcuts": self.max_factual_consensus_shortcuts,
                "thinking_escalations": self.thinking_escalations,
                "verifications_run": self.verifications_run,
                "verifications_passed": self.verifications_passed,
                "verifications_failed": self.verifications_failed,
                "verifications_soft_skipped": self.verifications_soft_skipped,
                "sstar_syntheses_run": self.sstar_syntheses_run,
                "math_oracles_run": self.math_oracles_run,
                "math_oracles_succeeded": self.math_oracles_succeeded,
                "tool_validations_failed": self.tool_validations_failed,
                "tool_repairs_fixed": self.tool_repairs_fixed,
                "post_synth_checks": self.post_synth_checks,
                "self_repairs_triggered": self.self_repairs_triggered,
                "self_repairs_fixed": self.self_repairs_fixed,
                "self_repairs_rollbacked": self.self_repairs_rollbacked,
                "cancelled_requests": self.cancelled_requests,
                "errors_total": self.errors_total,
            }


# ---------- Request Cancellation & 15s SSE Keepalive ----------

class RequestCancelled(Exception):
    """Raised when the downstream client disconnects and active upstream calls are aborted."""


class RequestCancel:
    """Per-request cancellation context that tracks & closes active upstream HTTPConnection sockets."""

    def __init__(self, stats: Stats | None = None) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._conns: set[http.client.HTTPConnection] = set()
        self._stats = stats
        self.reason = ""

    def is_cancelled(self) -> bool:
        return self.event.is_set()

    def register(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            if self.event.is_set():
                try:
                    conn.close()
                except Exception:
                    pass
                raise RequestCancelled(self.reason or "cancelled")
            self._conns.add(conn)

    def unregister(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            self._conns.discard(conn)

    def cancel(self, reason: str = "client_disconnected") -> None:
        conns_to_close: list[http.client.HTTPConnection] = []
        first_cancel = False
        with self._lock:
            if not self.event.is_set():
                first_cancel = True
                self.reason = reason
                self.event.set()
            conns_to_close = list(self._conns)
            self._conns.clear()
        if first_cancel and self._stats is not None:
            self._stats.inc("cancelled_requests")
        for conn in conns_to_close:
            try:
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except Exception:
                        pass
                conn.close()
            except Exception:
                pass


class SSEKeepalive:
    """Sends periodic `: dsv41-deep-working\\n\\n` SSE heartbeats and cancels upstream on BrokenPipe/Reset/EOF."""

    def __init__(
        self,
        write_fn: Any,
        lock: threading.Lock,
        cancel_ctx: RequestCancel,
        interval_s: float = 15.0,
        client_sock: Any = None,
    ) -> None:
        self._write_fn = write_fn
        self._lock = lock
        self._cancel_ctx = cancel_ctx
        self._interval_s = max(0.02, float(interval_s))
        self._client_sock = client_sock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="dsv41-sse-keepalive", daemon=True)
        self._thread.start()

    def _peer_closed(self) -> bool:
        sock = self._client_sock
        if sock is None or not hasattr(sock, "recv"):
            return False
        flags = getattr(socket, "MSG_PEEK", 0) | getattr(socket, "MSG_DONTWAIT", 0)
        if not flags:
            return False
        try:
            data = sock.recv(1, flags)
            return data == b""
        except BlockingIOError:
            return False
        except (ConnectionResetError, BrokenPipeError, OSError):
            return True
        except Exception:
            return False

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            if self._cancel_ctx.is_cancelled():
                break
            if self._peer_closed():
                self._cancel_ctx.cancel("client_disconnected")
                break
            with self._lock:
                if self._stop.is_set() or self._cancel_ctx.is_cancelled():
                    break
                try:
                    self._write_fn(b": dsv41-deep-working\n\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self._cancel_ctx.cancel("client_disconnected")
                    break
                except Exception:
                    break

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._thread = None


# ---------- Hardened Docker Execution-in-the-Loop Verifier ----------

FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)

LANG_MAP: dict[str, str] = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "hh": "cpp",
    "hxx": "cpp",
    "c": "c",
    "h": "c",
    "cu": "cuda",
    "cuda": "cuda",
    "cuh": "cuda",
    "sh": "bash",
    "bash": "bash",
    "shell": "bash",
    "sql": "sql",
    "sqlite": "sql",
    "sqlite3": "sql",
    "json": "json",
    "yaml": "yaml",
    "yml": "yaml",
}

EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".c": "c",
    ".h": "c",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".sh": "bash",
    ".sql": "sql",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
}

NETWORK_MODULES = frozenset({
    "urllib", "urllib3", "requests", "httpx", "aiohttp", "socket", "http",
    "websockets", "paramiko", "ftplib", "smtplib", "imaplib", "poplib",
    "xmlrpc", "grpc", "flask", "fastapi", "uvicorn", "django", "starlette",
    "tornado", "sanic", "quart", "bottle", "gradio", "streamlit", "socketserver",
})

GUI_MODULES = frozenset({
    "tkinter", "pygame", "wx", "PyQt5", "PyQt6", "PySide2", "PySide6", "kivy", "pyglet", "turtle",
})

SUBPROC_MODULES = frozenset({"subprocess", "pty"})

FILE_WRITE_OS_ATTRS = frozenset({
    "system", "popen", "remove", "unlink", "rmdir", "mkdir", "makedirs", "rename", "replace",
})

FILE_WRITE_SHUTIL_ATTRS = frozenset({"rmtree", "copy", "copy2", "copyfile", "copytree", "move"})

PY_COMPILED_SENTINEL = "__DSV41_PY_COMPILED__"
HARNESS_COMPILED_SENTINEL = "__DSV41_HARNESS_COMPILED__"

MISSING_MOD_RE = re.compile(
    r"(?:ModuleNotFoundError|ImportError):\s*No module named ['\"]?([A-Za-z0-9_.-]+)['\"]?"
)
MISSING_SO_RE = re.compile(
    r"ImportError:\s*lib[^\s:]+\.so[^\s:]*:\s*cannot open shared object file", re.I
)

NON_SQLITE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("clickhouse", re.compile(r"\b(?:CREATE\s+ENGINE|ENGINE\s*=\s*\w+|MergeTree|MaterializedView|LowCardinality|Nullable\s*\(|SETTINGS\s+\w+\s*=)", re.I)),
    ("postgres", re.compile(r"(?:::[a-z_][a-z0-9_]*|\b(?:BIGSERIAL|SERIAL|TIMESTAMPTZ|JSONB|ILIKE|CREATE\s+EXTENSION|LANGUAGE\s+plpgsql|DISTINCT\s+ON|GENERATED\s+ALWAYS\s+AS\s+IDENTITY)\b|\$\$)", re.I)),
    ("mysql", re.compile(r"\b(?:AUTO_INCREMENT|ON\s+DUPLICATE\s+KEY|DELIMITER\s+\S+|UNSIGNED\s+(?:INT|BIGINT|SMALLINT|TINYINT))\b", re.I)),
    ("tsql_oracle", re.compile(r"\b(?:NVARCHAR|DECLARE\s+@\w+|CONNECT\s+BY|START\s+WITH)\b", re.I)),
]

JSON_YAML_PROMPT_RE = re.compile(
    r"\b(json|yaml|yml|config(?:uration)?|manifest|docker[- ]?compose|kubernetes|k8s|helm|workflow|github\s+actions|openapi|swagger|ansible|schema|конфиг|манифест)\b",
    re.I,
)

SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
FILENAME_TOKEN_RE = re.compile(r"([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:py|cpp|cc|cxx|hpp|hh|hxx|c|h|cu|cuh|sh|sql|json|yaml|yml))\b")


def prompt_wants_json_or_yaml(user_prompt: str | None) -> bool:
    if user_prompt is None:
        return True
    return bool(JSON_YAML_PROMPT_RE.search(user_prompt))


def sanitize_rel_path(raw_name: str) -> str | None:
    name = raw_name.strip().strip("\"'`()[]<>:,;")
    if not name or name.startswith("/") or "\\" in name or ".." in name:
        return None
    while name.startswith("./"):
        name = name[2:]
    if not name or name.startswith("/") or ".." in name:
        return None
    parts = [p for p in name.split("/") if p and p != "."]
    if not parts or len(parts) > 4:
        return None
    joined = "/".join(parts)
    if not SAFE_PATH_RE.match(joined) or len(joined) > 96:
        return None
    return joined


def analyze_python_ast_safety(code: str) -> dict[str, Any]:
    """Use stdlib ast.parse to decide if Python code is safe to run under `timeout 5`.

    Only skips interactive `input()`, network, GUI, subprocess, or file-write calls.
    Explicitly allows `while True` loops since `timeout 5` protects execution.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {
            "syntax_ok": False,
            "safe_to_run": True,
            "has_exec_markers": False,
            "skip_reason": None,
        }

    skip_reason: str | None = None
    has_exec_markers = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            has_exec_markers = True
        elif isinstance(node, ast.If):
            # Detect `if __name__ == "__main__":`
            test = node.test
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__":
                for comp in test.comparators:
                    if isinstance(comp, ast.Constant) and comp.value == "__main__":
                        has_exec_markers = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in NETWORK_MODULES:
                    skip_reason = skip_reason or f"network:{top}"
                elif top in GUI_MODULES:
                    skip_reason = skip_reason or f"gui:{top}"
                elif top in SUBPROC_MODULES:
                    skip_reason = skip_reason or f"subprocess:{top}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in NETWORK_MODULES:
                skip_reason = skip_reason or f"network:{mod}"
            elif mod in GUI_MODULES:
                skip_reason = skip_reason or f"gui:{mod}"
            elif mod in SUBPROC_MODULES:
                skip_reason = skip_reason or f"subprocess:{mod}"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id == "print":
                    has_exec_markers = True
                elif fn.id == "input":
                    skip_reason = skip_reason or "interactive:input"
                elif fn.id == "open":
                    mode_node = node.args[1] if len(node.args) >= 2 else None
                    if mode_node is None:
                        for kw in node.keywords:
                            if kw.arg == "mode":
                                mode_node = kw.value
                                break
                    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
                        if any(ch in mode_node.value for ch in ("w", "a", "x", "+")):
                            skip_reason = skip_reason or "file_write:open"
            elif isinstance(fn, ast.Attribute):
                attr = fn.attr
                base_name = fn.value.id if isinstance(fn.value, ast.Name) else ""
                if attr == "main" and base_name in ("unittest", "pytest"):
                    has_exec_markers = True
                elif attr == "getpass":
                    skip_reason = skip_reason or "interactive:getpass"
                elif attr in ("write_text", "write_bytes"):
                    skip_reason = skip_reason or f"file_write:{attr}"
                elif attr == "imshow":
                    skip_reason = skip_reason or "gui:imshow"
                elif attr == "show" and (
                    base_name in ("plt", "pyplot", "fig", "img", "image")
                    or (isinstance(fn.value, ast.Attribute) and fn.value.attr == "pyplot")
                ):
                    skip_reason = skip_reason or "gui:show"
                elif base_name == "os" and (attr in FILE_WRITE_OS_ATTRS or attr.startswith(("exec", "spawn"))):
                    skip_reason = skip_reason or f"file_write:os.{attr}"
                elif base_name == "shutil" and attr in FILE_WRITE_SHUTIL_ATTRS:
                    skip_reason = skip_reason or f"file_write:shutil.{attr}"
                elif base_name == "asyncio" and attr in ("open_connection", "start_server"):
                    skip_reason = skip_reason or f"network:asyncio.{attr}"

    return {
        "syntax_ok": True,
        "safe_to_run": skip_reason is None,
        "has_exec_markers": has_exec_markers,
        "skip_reason": skip_reason,
    }


def detect_missing_third_party_import(stderr: str, staged_modules: set[str] | None = None) -> str | None:
    """Return missing 3rd-party module name if stderr indicates a missing non-stdlib package."""
    if not stderr:
        return None
    if MISSING_SO_RE.search(stderr):
        return "native_shared_library"
    m = MISSING_MOD_RE.search(stderr)
    if not m:
        return None
    full_mod = m.group(1)
    top_mod = full_mod.split(".")[0]
    if top_mod in STDLIB_MODULES:
        return None
    if staged_modules and top_mod in staged_modules:
        return None
    return full_mod


def detect_non_sqlite_sql_dialect(code: str) -> str | None:
    for dialect, pat in NON_SQLITE_PATTERNS:
        if pat.search(code):
            return dialect
    return None


def _extract_filename_hint(
    text: str,
    match_start: int,
    fence_info: str,
    code: str,
) -> str | None:
    # 1. Inside fence info string: e.g. ```python:foo.py or ```cpp bar.hpp or ```cpp title="bar.hpp"
    m = FILENAME_TOKEN_RE.search(fence_info or "")
    if m:
        s = sanitize_rel_path(m.group(1))
        if s:
            return s

    # 2. First two lines inside the code block: e.g. `# foo.py`, `// bar.hpp`, `/* bar.hpp */`, `-- schema.sql`
    first_lines = code.splitlines()[:2]
    for ln in first_lines:
        stripped = ln.strip()
        if stripped.startswith(("#", "//", "/*", "--")):
            m = FILENAME_TOKEN_RE.search(stripped)
            if m:
                s = sanitize_rel_path(m.group(1))
                if s:
                    return s

    # 3. Up to 2 non-empty lines immediately preceding the opening fence
    prefix = text[max(0, match_start - 260) : match_start]
    prev_lines = [ln.strip() for ln in prefix.splitlines() if ln.strip()][-2:]
    for ln in reversed(prev_lines):
        if len(ln) <= 140:
            m = FILENAME_TOKEN_RE.search(ln)
            if m:
                s = sanitize_rel_path(m.group(1))
                if s:
                    return s
    return None


def _lang_from_fence_and_filename(fence_info: str, filename: str | None) -> str | None:
    info = (fence_info or "").strip()
    first_tok = re.split(r"[\s:=]+", info)[0].lower() if info else ""
    lang = LANG_MAP.get(first_tok)
    if filename:
        ext = os.path.splitext(filename)[1].lower()
        ext_lang = EXT_TO_LANG.get(ext)
        if ext_lang:
            # Prefer specific header/cuda extension when fence says generic cpp/c or empty
            if not lang or (lang == "c" and ext_lang == "cpp") or (lang == "cpp" and ext_lang == "cuda"):
                lang = ext_lang
    return lang


def _pick_entry_file(lang: str, files: dict[str, str]) -> str:
    names = list(files.keys())
    if len(names) == 1:
        return names[0]
    if lang == "python":
        best_score = -1
        best_name = names[0]
        for n, c in files.items():
            base = os.path.basename(n).lower()
            score = 0
            if base.startswith("test_") or base.endswith("_test.py"):
                score += 100
            if base in ("main.py", "app.py", "run.py"):
                score += 80
            if 'if __name__' in c:
                score += 60
            if "assert " in c or "unittest.main" in c:
                score += 50
            if "import " in c:
                score += 10
            if score > best_score:
                best_score = score
                best_name = n
        return best_name
    if lang in ("cpp", "c"):
        for n, c in files.items():
            if re.search(r"\bint\s+main\s*\(", c):
                return n
        for n in names:
            if not n.endswith((".h", ".hpp", ".hh", ".hxx")):
                return n
        return names[0]
    if lang == "cuda":
        for n in names:
            if n.endswith(".cu"):
                return n
        return names[0]
    return names[0]


def extract_verifiable_bundle(text: str, user_prompt: str | None = None) -> dict[str, Any] | None:
    """Extract primary single-file or multi-file verifiable code bundle from `text`."""
    if not text or "```" not in text:
        return None
    allow_config = prompt_wants_json_or_yaml(user_prompt)

    blocks: list[dict[str, Any]] = []
    for m in FENCE_RE.finditer(text):
        fence_info = m.group(1) or ""
        code = m.group(2).strip()
        if len(code) < 2 or len(code) > 65536:
            continue
        fname = _extract_filename_hint(text, m.start(), fence_info, code)
        lang = _lang_from_fence_and_filename(fence_info, fname)
        if not lang:
            continue
        if lang in ("json", "yaml"):
            if not allow_config:
                continue
        elif fname is not None:
            if len(code) < 8:
                continue
        elif len(code) < 20:
            continue
        weight = len(code)
        if lang in ("cpp", "c", "python", "cuda"):
            weight += 600
        elif lang in ("sql", "bash"):
            weight += 250
        if lang in ("cpp", "c") and re.search(r"\bint\s+main\s*\(", code):
            weight += 1000
        if lang == "python" and ("def " in code or "class " in code or "assert " in code):
            weight += 500
        if lang == "cuda" and ("__global__" in code or "__device__" in code):
            weight += 600
        blocks.append({
            "lang": lang,
            "code": code,
            "filename": fname,
            "weight": weight,
            "pos": m.start(),
        })

    if not blocks:
        return None

    # Find highest-priority dominant block
    best_block = max(blocks, key=lambda b: b["weight"])
    dom_lang = best_block["lang"]

    # Upgrade C+C++ header pairs: if a `.h` header exists alongside `.cpp`, group as `cpp`
    def _family(b: dict[str, Any]) -> str:
        if b["lang"] == "c" and (b["filename"] or "").endswith(".h"):
            if any(o["lang"] == "cpp" for o in blocks):
                return "cpp"
            if any(o["lang"] == "cuda" for o in blocks):
                return "cuda"
        if b["lang"] in ("cpp", "c") and (b["filename"] or "").endswith((".h", ".hpp", ".cuh")):
            if any(o["lang"] == "cuda" for o in blocks):
                return "cuda"
        return b["lang"]

    dom_family = _family(best_block)
    family_blocks = [b for b in blocks if _family(b) == dom_family]

    # Multi-file bundle when >=2 blocks in the dominant family have distinct filenames (or header+source pair)
    if dom_family in ("python", "cpp", "c", "cuda") and len(family_blocks) >= 2:
        named_files: dict[str, str] = {}
        unnamed_blocks: list[dict[str, Any]] = []
        for b in family_blocks:
            fn = b["filename"]
            if fn:
                named_files[fn] = b["code"]
            else:
                unnamed_blocks.append(b)

        # Pair an unnamed header + unnamed main cpp if #include "..." matches or header guards present
        if len(named_files) >= 1 and unnamed_blocks and dom_family in ("cpp", "c", "cuda"):
            for idx_u, ub in enumerate(unnamed_blocks):
                if re.search(r"\bint\s+main\s*\(", ub["code"]):
                    ext = ".cpp" if dom_family == "cpp" else (".cu" if dom_family == "cuda" else ".c")
                    cand_name = f"main{ext}" if f"main{ext}" not in named_files else f"main_{idx_u}{ext}"
                    named_files[cand_name] = ub["code"]
        elif len(named_files) == 1 and unnamed_blocks and dom_family == "python":
            existing_mod = os.path.splitext(os.path.basename(next(iter(named_files))))[0]
            for ub in unnamed_blocks:
                if re.search(rf"\b(?:import|from)\s+{re.escape(existing_mod)}\b", ub["code"]):
                    named_files["test_entry.py"] = ub["code"]
                    break

        if len(named_files) >= 2:
            entry = _pick_entry_file(dom_family, named_files)
            return {
                "lang": dom_family,
                "code": named_files[entry],
                "files": named_files,
                "entry": entry,
                "multi_file": True,
            }

    default_ext = {
        "python": "cand.py",
        "cpp": "cand.cpp",
        "c": "cand.c",
        "cuda": "cand.cu",
        "bash": "cand.sh",
        "sql": "cand.sql",
        "json": "cand.json",
        "yaml": "cand.yaml",
    }.get(dom_lang, "cand.txt")
    entry_name = best_block["filename"] or default_ext
    return {
        "lang": dom_lang,
        "code": best_block["code"],
        "files": {entry_name: best_block["code"]},
        "entry": entry_name,
        "multi_file": False,
    }


def extract_verifiable_code(text: str, user_prompt: str | None = None) -> tuple[str, str] | None:
    """Backwards-compatible helper returning (normalized_lang, primary_code) or None."""
    b = extract_verifiable_bundle(text, user_prompt=user_prompt)
    return (b["lang"], b["code"]) if b else None


SQLITE_VERIFY_SCRIPT = r"""
import sqlite3, sys
sql = sys.stdin.read()
has_ddl = any(kw in sql.upper() for kw in ("CREATE TABLE", "CREATE TEMP TABLE", "CREATE TEMPORARY TABLE", "CREATE VIEW"))
conn = sqlite3.connect(":memory:")
try:
    conn.executescript(sql)
    print("OK")
except sqlite3.OperationalError as e:
    msg = str(e)
    low = msg.lower()
    if (not has_ddl) and ("no such table" in low or "no such column" in low):
        print("SYNTAX_OK_NO_SCHEMA")
        sys.exit(0)
    if "returning" in sql.lower() and "syntax error" in low and sqlite3.sqlite_version_info < (3, 35, 0):
        print("DIALECT_UNAVAILABLE:returning_old_sqlite", file=sys.stderr)
        sys.exit(126)
    print(f"SQLite OperationalError: {msg}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"SQLite error: {e}", file=sys.stderr)
    sys.exit(1)
finally:
    conn.close()
""".strip()

YAML_VERIFY_SCRIPT = r"""
import sys
try:
    import yaml
except ImportError:
    sys.exit(125)
data = sys.stdin.read()
try:
    list(yaml.safe_load_all(data))
    print("OK")
except Exception as e:
    print(f"YAML error: {e}", file=sys.stderr)
    sys.exit(1)
""".strip()

UNPACK_FILES_PY = (
    "python3 -c 'import json, os, sys\n"
    "for p, c in json.loads(sys.stdin.read()).items():\n"
    "    full = os.path.join(\"/tmp\", p)\n"
    "    os.makedirs(os.path.dirname(full), exist_ok=True)\n"
    "    with open(full, \"w\", encoding=\"utf-8\") as f:\n"
    "        f.write(c)\n'"
)


class SandboxVerifier:
    """Runs candidate code snippets/bundles in hardened ephemeral Docker containers (--network none)."""

    def __init__(
        self,
        enabled: bool = True,
        py_image: str = "local/pytorch:26.07-py3",
        cpp_image: str = "local/pytorch:26.07-py3",
        fallback_py_image: str = "python:3.12-slim",
        timeout_s: float = 14.0,
        use_asan: bool = True,
    ) -> None:
        self.enabled = enabled and (shutil.which("docker") is not None)
        self.py_image = py_image
        self.cpp_image = cpp_image
        self.fallback_py_image = fallback_py_image
        self.timeout_s = timeout_s
        self.use_asan = use_asan
        self._img_cache: dict[str, bool] = {}
        self._lock = threading.Lock()

    def _image_exists(self, image: str) -> bool:
        try:
            r = subprocess.run(
                ["docker", "image", "inspect", image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            return r.returncode == 0
        except Exception:
            return False

    def _has_image(self, image: str) -> bool:
        with self._lock:
            if image not in self._img_cache:
                self._img_cache[image] = self._image_exists(image)
            return self._img_cache[image]

    def _select_image(self, lang: str) -> str | None:
        if lang in ("python", "bash", "sql", "yaml"):
            for candidate in (self.py_image, self.cpp_image, self.fallback_py_image):
                if candidate and self._has_image(candidate):
                    return candidate
            return None
        if lang in ("cpp", "c", "cuda"):
            for candidate in (self.cpp_image, self.py_image):
                if candidate and self._has_image(candidate):
                    return candidate
            return None
        return None

    def _run_docker(
        self,
        image: str,
        inner_cmd: str,
        stdin_bytes: bytes,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str, int, bool]:
        """Run hardened Docker container with unique name & guaranteed `docker rm -f` cleanup on timeout."""
        cname = f"dsv41-sbx-{secrets.token_hex(6)}"
        eff_timeout = timeout_s if timeout_s is not None else self.timeout_s
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            cname,
            "-i",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,exec,size=128m",
            "--memory",
            "768m",
            "--cpus",
            "2",
            "--pids-limit",
            "64",
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            "--user",
            "65534:65534",
            "--entrypoint",
            "",
            image,
            "sh",
            "-c",
            inner_cmd,
        ]
        t0 = time.monotonic()
        needs_force_rm = False
        try:
            proc = subprocess.run(
                cmd,
                input=stdin_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=eff_timeout,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            stdout = proc.stdout.decode("utf-8", errors="replace").strip()
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            return proc.returncode, stdout, stderr, elapsed_ms, False
        except subprocess.TimeoutExpired:
            needs_force_rm = True
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return 124, "", f"sandbox timed out after {eff_timeout:.0f}s", elapsed_ms, True
        except Exception as exc:
            needs_force_rm = True
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return -1, "", f"sandbox runner error: {exc}", elapsed_ms, False
        finally:
            if needs_force_rm:
                try:
                    subprocess.run(
                        ["docker", "rm", "-f", cname],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                except Exception:
                    pass

    def _verify_json_local(self, code: str) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            json.loads(code)
            return {
                "lang": "json",
                "mode": "json.loads",
                "ok": True,
                "status": "PASS",
                "returncode": 0,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "stdout": "OK",
                "stderr": "",
            }
        except Exception as exc:
            return {
                "lang": "json",
                "mode": "json.loads",
                "ok": False,
                "status": "FAIL",
                "returncode": 1,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "stdout": "",
                "stderr": f"JSONDecodeError: {exc}"[:1200],
            }

    def verify_bundle(
        self,
        bundle: dict[str, Any],
        force_exec: bool = False,
    ) -> dict[str, Any] | None:
        if not self.enabled or not bundle:
            return None

        lang = bundle["lang"]
        code = bundle["code"]
        files: dict[str, str] = bundle.get("files") or {}
        entry: str = bundle.get("entry") or "cand"
        multi_file: bool = bool(bundle.get("multi_file")) and len(files) > 1

        if lang == "json":
            return self._verify_json_local(code)

        if lang == "sql":
            dialect = detect_non_sqlite_sql_dialect(code)
            if dialect:
                return {
                    "lang": "sql",
                    "mode": "sqlite3-check",
                    "ok": True,
                    "status": "DIALECT_UNAVAILABLE",
                    "returncode": 0,
                    "elapsed_ms": 0,
                    "stdout": "",
                    "stderr": f"skipped sqlite3 check for non-SQLite dialect ({dialect})",
                }

        image = self._select_image(lang)
        if not image:
            return None

        staged_modules: set[str] = set()
        for fn in files:
            base = os.path.basename(fn)
            if base.endswith(".py"):
                staged_modules.add(os.path.splitext(base)[0])

        stdin_bytes: bytes
        eff_timeout = self.timeout_s
        mode = ""
        inner_cmd = ""

        if lang == "python":
            if multi_file:
                safety_all = [analyze_python_ast_safety(c) for fn, c in files.items() if fn.endswith(".py")]
                safe_to_run = force_exec or all(s["safe_to_run"] for s in safety_all)
                has_markers = any(s["has_exec_markers"] for s in safety_all)
                py_paths = " ".join(f"/tmp/{fn}" for fn in files if fn.endswith(".py"))
                if safe_to_run:
                    mode = "multi-compile+run" if (has_markers or force_exec) else "multi-compile+import-smoke"
                    run_part = (
                        f" && echo {PY_COMPILED_SENTINEL} && "
                        f"timeout 5 python3 -I -c \"import sys, runpy; sys.path.insert(0, '/tmp'); "
                        f"runpy.run_path('/tmp/{entry}', run_name='__main__')\""
                    )
                else:
                    mode = "multi-py_compile"
                    run_part = ""
                inner_cmd = f"{UNPACK_FILES_PY} && python3 -m py_compile {py_paths}{run_part}"
                stdin_bytes = json.dumps(files, ensure_ascii=False).encode("utf-8")
            else:
                safety = analyze_python_ast_safety(code)
                safe_to_run = force_exec or safety["safe_to_run"]
                if safe_to_run:
                    mode = "compile+run" if (safety["has_exec_markers"] or force_exec) else "compile+import-smoke"
                    inner_cmd = (
                        f"cat > /tmp/cand.py && python3 -m py_compile /tmp/cand.py && "
                        f"echo {PY_COMPILED_SENTINEL} && timeout 5 python3 -I /tmp/cand.py"
                    )
                else:
                    mode = "py_compile"
                    inner_cmd = "cat > /tmp/cand.py && python3 -m py_compile /tmp/cand.py"
                stdin_bytes = code.encode("utf-8")

        elif lang in ("cpp", "c"):
            compiler = "g++ -std=c++20" if lang == "cpp" else "gcc -std=c17"
            libs = "-pthread" if lang == "cpp" else "-pthread -lm"
            san_flags = "-fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g" if self.use_asan else "-O2"
            san_env = "ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 " if self.use_asan else ""
            tag_prefix = "g++20" if lang == "cpp" else "gcc17"

            if multi_file:
                src_exts = (".cpp", ".cc", ".cxx") if lang == "cpp" else (".c",)
                srcs = [f"/tmp/{fn}" for fn in files if fn.endswith(src_exts)]
                if not srcs:
                    srcs = [f"/tmp/{fn}" for fn in files]
                src_arg = " ".join(srcs)
                has_main = any(re.search(r"\bint\s+main\s*\(", c) for c in files.values())
                if has_main:
                    mode = f"multi-{tag_prefix}-asan+run" if self.use_asan else f"multi-{tag_prefix}+run"
                    inner_cmd = (
                        f"{UNPACK_FILES_PY} && "
                        f"timeout 8 {compiler} -Wall -Wextra -Werror=return-type {san_flags} -I/tmp {src_arg} {libs} -o /tmp/a.out && "
                        f"{san_env}timeout 5 /tmp/a.out"
                    )
                else:
                    mode = f"multi-{tag_prefix}-syntax"
                    inner_cmd = (
                        f"{UNPACK_FILES_PY} && "
                        f"timeout 8 {compiler} -Wall -Wextra -Werror=return-type -I/tmp -fsyntax-only {src_arg}"
                    )
                stdin_bytes = json.dumps(files, ensure_ascii=False).encode("utf-8")
            else:
                ext = "cpp" if lang == "cpp" else "c"
                has_main = bool(re.search(r"\bint\s+main\s*\(", code))
                if has_main:
                    mode = f"{tag_prefix}-asan+run" if self.use_asan else f"{tag_prefix}+run"
                    inner_cmd = (
                        f"cat > /tmp/cand.{ext} && "
                        f"timeout 8 {compiler} -Wall -Wextra -Werror=return-type {san_flags} /tmp/cand.{ext} {libs} -o /tmp/a.out && "
                        f"{san_env}timeout 5 /tmp/a.out"
                    )
                else:
                    mode = f"{tag_prefix}-syntax"
                    inner_cmd = (
                        f"cat > /tmp/cand.{ext} && "
                        f"timeout 8 {compiler} -Wall -Wextra -Werror=return-type -fsyntax-only /tmp/cand.{ext}"
                    )
                stdin_bytes = code.encode("utf-8")

        elif lang == "cuda":
            eff_timeout = max(self.timeout_s, 18.0)
            if multi_file:
                cu_files = [fn for fn in files if fn.endswith(".cu")]
                if not cu_files:
                    cu_files = [entry]
                compile_cmds = " && ".join(
                    f"timeout 10 nvcc -std=c++20 -I/tmp -c /tmp/{fn} -o /tmp/{idx}.o"
                    for idx, fn in enumerate(cu_files)
                )
                inner_cmd = f"command -v nvcc >/dev/null 2>&1 || exit 125; {UNPACK_FILES_PY} && {compile_cmds}"
                stdin_bytes = json.dumps(files, ensure_ascii=False).encode("utf-8")
                mode = "multi-nvcc-compile"
            else:
                inner_cmd = (
                    "command -v nvcc >/dev/null 2>&1 || exit 125; "
                    "cat > /tmp/cand.cu && timeout 10 nvcc -std=c++20 -c /tmp/cand.cu -o /tmp/cand.o"
                )
                stdin_bytes = code.encode("utf-8")
                mode = "nvcc-compile"

        elif lang == "bash":
            inner_cmd = "cat > /tmp/cand.sh && bash -n /tmp/cand.sh"
            stdin_bytes = code.encode("utf-8")
            mode = "bash-n"

        elif lang == "sql":
            inner_cmd = f"timeout 5 python3 -I -c {json.dumps(SQLITE_VERIFY_SCRIPT)}"
            stdin_bytes = code.encode("utf-8")
            mode = "sqlite3-check"

        elif lang == "yaml":
            inner_cmd = f"timeout 5 python3 -I -c {json.dumps(YAML_VERIFY_SCRIPT)}"
            stdin_bytes = code.encode("utf-8")
            mode = "yaml.safe_load"

        else:
            return None

        rc, stdout, stderr, elapsed_ms, _timed_out = self._run_docker(
            image=image,
            inner_cmd=inner_cmd,
            stdin_bytes=stdin_bytes,
            timeout_s=eff_timeout,
        )

        # Strip compile sentinel for Python
        py_compiled = False
        if lang == "python" and PY_COMPILED_SENTINEL in stdout:
            py_compiled = True
            stdout_lines = [ln for ln in stdout.splitlines() if ln.strip() != PY_COMPILED_SENTINEL]
            stdout = "\n".join(stdout_lines).strip()

        status = "PASS" if rc == 0 else "FAIL"
        ok = rc == 0

        # Downgrade missing 3rd-party Python import to IMPORT_UNAVAILABLE (soft pass after py_compile)
        if lang == "python" and rc != 0 and py_compiled:
            missing_pkg = detect_missing_third_party_import(stderr, staged_modules=staged_modules)
            if missing_pkg:
                status = "IMPORT_UNAVAILABLE"
                ok = True
                mode = f"{mode}->py_compile"
                stderr = f"missing 3rd-party module '{missing_pkg}' (py_compile PASSED; skipped runtime)"

        # Downgrade missing nvcc or missing PyYAML tool cleanly
        if lang in ("cuda", "yaml") and rc == 125:
            status = "TOOL_UNAVAILABLE"
            ok = True
            stderr = f"tool unavailable in sandbox image ({image})"

        # Downgrade SQL dialect incompatibility cleanly
        if lang == "sql" and rc == 126:
            status = "DIALECT_UNAVAILABLE"
            ok = True

        res: dict[str, Any] = {
            "lang": lang,
            "mode": mode,
            "ok": ok,
            "status": status,
            "returncode": rc,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout[:800],
            "stderr": stderr[:1200],
        }
        if multi_file:
            res["files"] = list(files.keys())
        return res

    def verify_snippet(self, lang: str, code: str, force_exec: bool = False) -> dict[str, Any] | None:
        ext = {"python": "cand.py", "cpp": "cand.cpp", "c": "cand.c", "cuda": "cand.cu", "bash": "cand.sh", "sql": "cand.sql", "json": "cand.json", "yaml": "cand.yaml"}.get(lang, "cand.txt")
        return self.verify_bundle(
            {"lang": lang, "code": code, "files": {ext: code}, "entry": ext, "multi_file": False},
            force_exec=force_exec,
        )

    def verify_with_harness(
        self,
        bundle: dict[str, Any],
        harness_code: str,
    ) -> dict[str, Any] | None:
        """Execute candidate code bundle against an S* synthesized test harness in Docker."""
        if not self.enabled or not bundle or not harness_code:
            return None
        lang = bundle["lang"]
        if lang not in ("python", "cpp", "c"):
            return None
        image = self._select_image(lang)
        if not image:
            return None

        files = dict(bundle.get("files") or {})
        entry = bundle.get("entry") or ("cand.py" if lang == "python" else f"cand.{lang}")

        if lang == "python":
            h_safety = analyze_python_ast_safety(harness_code)
            if not h_safety["safe_to_run"]:
                return {
                    "lang": "python",
                    "mode": "sstar-harness",
                    "ok": False,
                    "status": "HARNESS_ERROR",
                    "returncode": 2,
                    "elapsed_ms": 0,
                    "stdout": "",
                    "stderr": f"unsafe harness skipped ({h_safety['skip_reason']})",
                }
            stage = dict(files)
            if "cand_impl.py" not in stage:
                stage["cand_impl.py"] = bundle["code"]
            if "cand_impl" in harness_code:
                test_src = harness_code
            else:
                test_src = "from cand_impl import *\n\n" + harness_code
            stage["sstar_test.py"] = test_src
            inner_cmd = (
                f"{UNPACK_FILES_PY} && "
                f"python3 -m py_compile /tmp/sstar_test.py && echo {HARNESS_COMPILED_SENTINEL} && "
                f"timeout 5 python3 -I -c \"import sys, runpy; sys.path.insert(0, '/tmp'); "
                f"runpy.run_path('/tmp/sstar_test.py', run_name='__main__')\""
            )
            stdin_bytes = json.dumps(stage, ensure_ascii=False).encode("utf-8")
            rc, stdout, stderr, elapsed_ms, timed_out = self._run_docker(image, inner_cmd, stdin_bytes)
            harness_compiled = HARNESS_COMPILED_SENTINEL in stdout
            if harness_compiled:
                stdout = "\n".join(ln for ln in stdout.splitlines() if ln.strip() != HARNESS_COMPILED_SENTINEL).strip()
            status = "PASS" if rc == 0 else "FAIL"
            if rc != 0:
                if timed_out or rc == 124:
                    status = "TIMEOUT"
                elif not harness_compiled:
                    status = "HARNESS_SYNTAX_ERROR"
                elif detect_missing_third_party_import(stderr, staged_modules={"cand_impl", "sstar_test"}):
                    status = "HARNESS_IMPORT_ERROR"
                elif ("sstar_test.py" in stderr and ("NameError:" in stderr or "ImportError:" in stderr or "AttributeError:" in stderr)):
                    status = "HARNESS_SYMBOL_ERROR"
            return {
                "lang": "python",
                "mode": "sstar-python",
                "ok": rc == 0,
                "status": status,
                "returncode": rc,
                "elapsed_ms": elapsed_ms,
                "stdout": stdout[:800],
                "stderr": stderr[:1200],
            }

        # C / C++ S* harness
        is_cpp = lang == "cpp"
        hdr_name = "cand_impl.hpp" if is_cpp else "cand_impl.h"
        test_name = "sstar_test.cpp" if is_cpp else "sstar_test.c"
        compiler = "g++ -std=c++20" if is_cpp else "gcc -std=c17"
        libs = "-pthread" if is_cpp else "-pthread -lm"
        san_flags = "-fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g" if self.use_asan else "-O2"
        san_env = "ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 " if self.use_asan else ""

        stage = {}
        extra_srcs: list[str] = []
        for fn, c in files.items():
            patched = re.sub(r"\bint\s+main\s*\(", "int _dsv41_orig_main(", c)
            stage[fn] = patched
            if bundle.get("multi_file") and fn.endswith((".cpp", ".cc", ".cxx") if is_cpp else (".c",)):
                extra_srcs.append(f"/tmp/{fn}")
        if bundle.get("multi_file"):
            hdrs = [fn for fn in files if fn.endswith((".h", ".hpp", ".hh", ".hxx"))]
            stage[hdr_name] = "\n".join(f'#include "{h}"' for h in hdrs) if hdrs else re.sub(r"\bint\s+main\s*\(", "int _dsv41_orig_main(", bundle["code"])
        else:
            stage[hdr_name] = re.sub(r"\bint\s+main\s*\(", "int _dsv41_orig_main(", bundle["code"])

        if hdr_name in harness_code:
            test_src = harness_code
        else:
            test_src = f'#include "{hdr_name}"\n\n' + harness_code
        stage[test_name] = test_src
        all_srcs = " ".join([f"/tmp/{test_name}"] + extra_srcs)
        inner_cmd = (
            f"{UNPACK_FILES_PY} && "
            f"timeout 8 {compiler} -Wall -Wextra -Werror=return-type {san_flags} -I/tmp {all_srcs} {libs} -o /tmp/sstar.out && "
            f"{san_env}timeout 5 /tmp/sstar.out"
        )
        stdin_bytes = json.dumps(stage, ensure_ascii=False).encode("utf-8")
        rc, stdout, stderr, elapsed_ms, timed_out = self._run_docker(image, inner_cmd, stdin_bytes)
        status = "PASS" if rc == 0 else "FAIL"
        if rc != 0:
            if timed_out or rc == 124:
                status = "TIMEOUT"
            elif f"{test_name}:" in stderr and "error:" in stderr:
                status = "HARNESS_COMPILE_ERROR"
        return {
            "lang": lang,
            "mode": f"sstar-{lang}",
            "ok": rc == 0,
            "status": status,
            "returncode": rc,
            "elapsed_ms": elapsed_ms,
            "stdout": stdout[:800],
            "stderr": stderr[:1200],
        }


def _record_verification_stat(stats: Stats, res: dict[str, Any] | None, post_synth: bool = False) -> None:
    if res is None:
        return
    stats.inc("verifications_run")
    if post_synth:
        stats.inc("post_synth_checks")
    st = res.get("status")
    if st == "PASS":
        stats.inc("verifications_passed")
    elif st == "FAIL":
        stats.inc("verifications_failed")
    else:
        stats.inc("verifications_soft_skipped")


def verify_single_candidate(
    verifier: SandboxVerifier | None,
    cand: dict[str, Any],
    stats: Stats,
    user_prompt: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Verify one candidate using its UNTRUNCATED raw_content. Returns (verif_result, bundle)."""
    if not verifier or not verifier.enabled:
        return None, None
    if cand.get("tool_calls"):
        return None, None
    raw_text = cand.get("raw_content") if cand.get("raw_content") is not None else (cand.get("content") or "")
    bundle = extract_verifiable_bundle(raw_text, user_prompt=user_prompt)
    if not bundle:
        return None, None
    res = verifier.verify_bundle(bundle)
    _record_verification_stat(stats, res, post_synth=False)
    return res, bundle


def verify_candidates(
    verifier: SandboxVerifier | None,
    candidates: list[tuple[str, dict[str, Any]]],
    stats: Stats,
    user_prompt: str | None = None,
) -> tuple[list[dict[str, Any] | None], list[dict[str, Any] | None]]:
    if not verifier or not verifier.enabled or not candidates:
        return [None] * len(candidates), [None] * len(candidates)
    if len(candidates) == 1:
        r, b = verify_single_candidate(verifier, candidates[0][1], stats, user_prompt=user_prompt)
        return [r], [b]
    results: list[dict[str, Any] | None] = [None] * len(candidates)
    bundles: list[dict[str, Any] | None] = [None] * len(candidates)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(candidates), 4)) as ex:
        fut_map = {
            ex.submit(verify_single_candidate, verifier, cand, stats, user_prompt): idx
            for idx, (_, cand) in enumerate(candidates)
        }
        for fut in concurrent.futures.as_completed(fut_map):
            idx = fut_map[fut]
            results[idx], bundles[idx] = fut.result()
    return results, bundles


def verify_text_code(
    verifier: SandboxVerifier | None,
    text: str,
    stats: Stats,
    user_prompt: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not verifier or not verifier.enabled:
        return None, None
    bundle = extract_verifiable_bundle(text or "", user_prompt=user_prompt)
    if not bundle:
        return None, None
    res = verifier.verify_bundle(bundle)
    _record_verification_stat(stats, res, post_synth=True)
    return res, bundle


def format_verification_block(verifications: list[dict[str, Any] | None]) -> str:
    lines: list[str] = []
    for idx, v in enumerate(verifications, 1):
        if not v:
            continue
        st = v.get("status") or ("PASS" if v["ok"] else "FAIL")
        status_str = st if v["ok"] else f"FAIL (exit={v['returncode']})"
        files_note = f", files={','.join(v['files'])}" if v.get("files") else ""
        entry = [f"- **Candidate {idx}** (`{v['lang']}` / `{v['mode']}`{files_note}, {v['elapsed_ms']} ms): **{status_str}**"]
        if v.get("stderr"):
            entry.append(f"  stderr:\n  ```\n  {v['stderr']}\n  ```")
        if v.get("stdout"):
            entry.append(f"  stdout:\n  ```\n  {v['stdout']}\n  ```")
        lines.append("\n".join(entry))
    if not lines:
        return ""
    return "### Execution-in-the-Loop Sandbox Verification Results (Docker `--network none`)\n" + "\n".join(lines)


def format_verification_oneline(verifications: list[dict[str, Any] | None]) -> str:
    parts = []
    for idx, v in enumerate(verifications, 1):
        if not v:
            continue
        st = v.get("status") or ("PASS" if v["ok"] else "FAIL")
        parts.append(f"C{idx}={v['lang']}:{st}")
    return ", ".join(parts)


def build_self_repair_note(v: dict[str, Any], sstar_fail: dict[str, Any] | None = None) -> str:
    parts: list[str] = []
    if v and not v["ok"]:
        parts.append(
            f"The code in your draft answer failed verification (`{v['lang']}` / `{v['mode']}`, exit={v['returncode']})."
        )
        if v.get("stderr"):
            parts.append(f"Compiler / runtime stderr:\n```\n{v['stderr']}\n```")
        if v.get("stdout"):
            parts.append(f"Stdout:\n```\n{v['stdout']}\n```")
    if sstar_fail and not sstar_fail["ok"]:
        parts.append(
            f"The code failed the synthesized edge-case test harness (`{sstar_fail['mode']}`, exit={sstar_fail['returncode']})."
        )
        if sstar_fail.get("stderr"):
            parts.append(f"Test harness stderr:\n```\n{sstar_fail['stderr']}\n```")
        if sstar_fail.get("stdout"):
            parts.append(f"Test harness stdout:\n```\n{sstar_fail['stdout']}\n```")
    parts.append(
        "Fix every reported error so the complete solution compiles cleanly and passes all checks, "
        "preserving the rest of the answer and matching the user's language. "
        "Do not mention the sandbox or internal repair pass."
    )
    return "\n\n".join(parts)


# ---------- S* Test Synthesis & SymPy Math Oracle Helpers ----------

def _normalize_code_for_diff(code: str) -> str:
    # Strip single-line comments and collapse whitespace to see if implementations genuinely differ
    lines = []
    for ln in code.splitlines():
        s = re.sub(r"(#|//).*$", "", ln).strip()
        if s:
            lines.append(re.sub(r"\s+", " ", s))
    return "\n".join(lines)


def should_trigger_sstar(
    candidates: list[tuple[str, dict[str, Any]]],
    verifications: list[dict[str, Any] | None],
    bundles: list[dict[str, Any] | None],
) -> tuple[bool, str, list[int]]:
    """Return (should_run, target_lang, eligible_indices) for S* / CodeT test synthesis."""
    by_lang: dict[str, list[int]] = {}
    for idx, ((_, cand), v, b) in enumerate(zip(candidates, verifications, bundles)):
        if cand.get("tool_calls") or not b or not v:
            continue
        if v.get("status") in ("IMPORT_UNAVAILABLE", "TOOL_UNAVAILABLE", "DIALECT_UNAVAILABLE"):
            continue
        lang = b["lang"]
        if lang not in ("python", "cpp", "c"):
            continue
        by_lang.setdefault(lang, []).append(idx)

    if not by_lang:
        return False, "", []
    target_lang, idxs = max(by_lang.items(), key=lambda kv: len(kv[1]))
    if len(idxs) < 2:
        return False, "", []

    # Condition (a): none of the eligible candidates had assertions / main()
    def _has_real_exec_tests(v: dict[str, Any]) -> bool:
        m = v.get("mode") or ""
        return ("compile+run" in m) or ("+run" in m)

    none_had_tests = all(not _has_real_exec_tests(verifications[i]) for i in idxs if verifications[i])
    if none_had_tests:
        return True, target_lang, idxs

    # Condition (b): >=2 candidates PASSED basic check yet their code differs substantially
    passing_idxs = [i for i in idxs if verifications[i] and verifications[i].get("status") == "PASS"]
    if len(passing_idxs) >= 2:
        norms = {_normalize_code_for_diff(bundles[i]["code"]) for i in passing_idxs if bundles[i]}
        if len(norms) >= 2:
            return True, target_lang, idxs

    return False, "", []


def extract_sstar_harness(text: str, target_lang: str) -> str | None:
    if not text or "```" not in text:
        return None
    best: str | None = None
    for m in FENCE_RE.finditer(text):
        info = (m.group(1) or "").strip()
        lang = _lang_from_fence_and_filename(info, None)
        code = m.group(2).strip()
        if len(code) < 16 or len(code) > 16384:
            continue
        if lang == target_lang or (target_lang == "cpp" and lang == "c") or lang is None:
            if best is None or len(code) > len(best):
                best = code
    return best


def is_sstar_harness_broken(results: list[dict[str, Any] | None]) -> bool:
    """Strictly fail-safe check: discard synthetic harness if it has syntax/compile/import/symbol errors or times out on ALL candidates."""
    valid_res = [r for r in results if r is not None]
    if not valid_res:
        return True
    if any(r.get("ok") for r in valid_res):
        return False
    broken_statuses = {
        "TIMEOUT",
        "HARNESS_ERROR",
        "HARNESS_SYNTAX_ERROR",
        "HARNESS_IMPORT_ERROR",
        "HARNESS_SYMBOL_ERROR",
        "HARNESS_COMPILE_ERROR",
    }
    if all(r.get("status") in broken_statuses for r in valid_res):
        return True
    if all(r.get("returncode") == 124 for r in valid_res):
        return True
    return False


def format_sstar_matrix(sstar_results: list[dict[str, Any] | None]) -> str:
    lines: list[str] = []
    for idx, r in enumerate(sstar_results, 1):
        if not r:
            continue
        st = "PASS" if r["ok"] else f"FAIL (exit={r['returncode']})"
        entry = [f"- **Candidate {idx}** (`{r['mode']}`, {r['elapsed_ms']} ms): **{st}**"]
        if r.get("stderr"):
            entry.append(f"  stderr:\n  ```\n  {r['stderr']}\n  ```")
        if r.get("stdout"):
            entry.append(f"  stdout:\n  ```\n  {r['stdout']}\n  ```")
        lines.append("\n".join(entry))
    if not lines:
        return ""
    return "### S* Synthesized Edge-Case & Distinguishing Test Matrix (Docker `--network none`)\n" + "\n".join(lines)


def format_sstar_oneline(sstar_results: list[dict[str, Any] | None]) -> str:
    parts = []
    for idx, r in enumerate(sstar_results, 1):
        if not r:
            continue
        parts.append(f"C{idx}:{'PASS' if r['ok'] else 'FAIL'}")
    return ", ".join(parts)


MATH_KEYWORDS_RE = re.compile(
    r"(?:"
    r"\b(?:solve|compute|calculate|evaluate|simplify|integral|integrate|derivative|differentiate|limit|"
    r"matrix|eigenvalue|eigenvector|determinant|probability|expected\s+value|variance|combinatorics|"
    r"permutation|permutations|combination|combinations|modulo|mod\s+\d+|prime|gcd|lcm|polynomial|"
    r"equation|inequality|series|sum\s+of|product\s+of|recurrence|fibonacci|binomial|factorial|"
    r"remainder|divisible|quadratic|logarithm|complex\s+number|optimization|converge|how\s+many\s+ways|"
    r"find\s+all\s+(?:real|integer|positive)?\s*(?:solutions|values|numbers)|exact\s+value|"
    r"triangle|circle|radius|area|volume|angle|hypot|pythagorean|diophantine|modular)\b"
    r"|(?:реши|вычисли|найди|вероятност|интеграл|производн|матриц|уравнени|неравенств|комбинатор|"
    r"остаток|делится|многочлен|предел|сколько\s+способов|число\s+способов|факториал|бином|собственн\w+\s+значен)"
    r"|\\(?:frac|dfrac|sum|int|prod|sqrt|binom|pmod|boxed|lim|infty)"
    r")",
    re.I,
)
MATH_EXPR_RE = re.compile(r"(?:\d+\s*[\^*/+=-]\s*\d+|\b[a-z]\s*\^\s*\d+|\$\s*[^$]{2,80}\s*\$)")


def looks_mathematical_prompt(text: str) -> bool:
    if not text:
        return False
    if MATH_KEYWORDS_RE.search(text):
        return True
    if len(MATH_EXPR_RE.findall(text)) >= 2:
        return True
    return False


def extract_user_prompt_text(req: dict[str, Any], is_responses: bool = False) -> str:
    if is_responses:
        inp = req.get("input")
        if isinstance(inp, str):
            return inp
        if isinstance(inp, list):
            for it in reversed(inp):
                if isinstance(it, dict) and it.get("role") == "user":
                    c = it.get("content")
                    if isinstance(c, str):
                        return c
                    if isinstance(c, list):
                        return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
        return ""
    msgs = req.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def should_trigger_math_oracle(
    candidates: list[tuple[str, dict[str, Any]]],
    user_prompt: str,
) -> bool:
    if len(candidates) < 2:
        return False
    if not looks_mathematical_prompt(user_prompt):
        return False
    for _, cand in candidates:
        if cand.get("tool_calls"):
            return False
        raw = cand.get("raw_content") if cand.get("raw_content") is not None else (cand.get("content") or "")
        if "```" in raw:
            return False
    ans_list = [extract_canonical_answer(c.get("raw_content") or c.get("content") or "") for _, c in candidates]
    non_empty = [a for a in ans_list if a]
    if len(set(non_empty)) >= 2:
        return True
    # Also trigger if candidates couldn't reach consensus and have differing numeric/boxed answers
    if len(non_empty) == 1 and len(candidates) >= 2:
        return True
    return False


def format_math_oracle_block(script: str, res: dict[str, Any]) -> str:
    return (
        "### Verified Symbolic/Numeric Computation (Docker SymPy/Python Oracle)\n"
        f"Executed in isolated sandbox (`{res['mode']}`, {res['elapsed_ms']} ms, exit=0).\n"
        f"Script:\n```python\n{script[:2000]}\n```\n"
        f"Verified exact output:\n```\n{res['stdout']}\n```"
    )


# ---------- Local <1ms JSON-Schema Tool-Call Validator ----------

def _build_tool_registry(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    reg: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return reg
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            name = fn.get("name")
            if isinstance(name, str) and name:
                reg[name] = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        elif t.get("type") == "function" and isinstance(t.get("name"), str) and t.get("name"):
            reg[t["name"]] = t.get("parameters") if isinstance(t.get("parameters"), dict) else {}
    return reg


def _check_json_type(val: Any, expected_type: Any) -> bool:
    if isinstance(expected_type, list):
        return any(_check_json_type(val, t) for t in expected_type)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    if expected_type == "null":
        return val is None
    return True


def validate_tool_calls(
    tool_calls: list[dict[str, Any]] | None,
    tools: list[dict[str, Any]] | None,
) -> list[str]:
    """Validate emitted tool_calls against req['tools'] JSON schema in <1ms. Returns list of errors."""
    if not tool_calls:
        return []
    reg = _build_tool_registry(tools)
    errors: list[str] = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            errors.append(f"tool_call[{idx}]: not an object")
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        raw_args = fn.get("arguments")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"tool_call[{idx}]: missing function name")
            continue
        if reg and name not in reg:
            errors.append(f"tool_call[{idx}] ({name}): unknown tool name (not in tools)")
            continue
        if isinstance(raw_args, dict):
            parsed = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except Exception as exc:
                errors.append(f"tool_call[{idx}] ({name}): invalid JSON arguments ({exc})")
                continue
        else:
            errors.append(f"tool_call[{idx}] ({name}): arguments must be JSON string or object")
            continue

        schema = reg.get(name) or {}
        if schema:
            if schema.get("type") == "object" and not isinstance(parsed, dict):
                errors.append(f"tool_call[{idx}] ({name}): arguments must be a JSON object")
                continue
            if isinstance(parsed, dict):
                req_fields = schema.get("required") or []
                for rf in req_fields:
                    if rf not in parsed:
                        errors.append(f"tool_call[{idx}] ({name}): missing required field '{rf}'")
                props = schema.get("properties")
                if isinstance(props, dict):
                    for k, v in parsed.items():
                        if k in props and isinstance(props[k], dict):
                            ps = props[k]
                            if "type" in ps and not _check_json_type(v, ps["type"]):
                                errors.append(
                                    f"tool_call[{idx}] ({name}): field '{k}' expected type {ps['type']}, got {type(v).__name__}"
                                )
                            if "enum" in ps and isinstance(ps["enum"], list) and v not in ps["enum"]:
                                errors.append(
                                    f"tool_call[{idx}] ({name}): field '{k}' value {v!r} not in enum {ps['enum']}"
                                )
                    if schema.get("additionalProperties") is False:
                        extras = [k for k in parsed if k not in props]
                        if extras:
                            errors.append(f"tool_call[{idx}] ({name}): unexpected fields {extras}")
    return errors


def format_tool_validation_block(
    candidates: list[tuple[str, dict[str, Any]]],
    tools: list[dict[str, Any]] | None,
) -> str:
    if not tools:
        return ""
    lines: list[str] = []
    for idx, (_, cand) in enumerate(candidates, 1):
        tcs = cand.get("tool_calls")
        if not tcs:
            continue
        errs = validate_tool_calls(tcs, tools)
        if errs:
            lines.append(f"- **Candidate {idx}**: INVALID tool_calls — " + "; ".join(errs))
        else:
            lines.append(f"- **Candidate {idx}**: VALID tool_calls ({len(tcs)} call(s))")
    if not lines or all("VALID tool_calls" in ln for ln in lines):
        return ""
    return "### Local JSON-Schema Tool-Call Validation Results\n" + "\n".join(lines)


# ---------- Candidate Parsing, Canonical Consensus & Request Helpers ----------

def normalize_for_consensus(text: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} with balanced nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


LATEX_FRAC_RE = re.compile(r"^\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}$")
MCQ_ONLY_RE = re.compile(r"^(?:option\s+|choice\s+|answer\s*[:=]\s*)?\(?([A-J])\)?\.?$", re.I)
FINAL_LINE_RE = re.compile(
    r"(?:final\s+answer|answer|ответ)\s*(?:is|:|=)\s*\*?\*?([^\n.?!]{1,80})",
    re.I,
)


def canonicalize_answer_value(val: str) -> str | None:
    if not val:
        return None
    s = val.strip()
    s = re.sub(r"^[\$]+|[\$]+$", "", s).strip()
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\s*\{([^{}]*)\}", r"\1", s)
    s = s.strip("*_`\"' ").rstrip(".,;:")
    if not s or len(s) > 120:
        return None

    # MCQ letter check (only when standalone letter like "(B)", "Option B", "B")
    m_mcq = MCQ_ONLY_RE.match(s)
    if m_mcq:
        return f"mcq:{m_mcq.group(1).lower()}"

    # LaTeX fraction -> a/b
    m_frac = LATEX_FRAC_RE.match(s)
    if m_frac:
        s_num = f"{m_frac.group(1).strip()}/{m_frac.group(2).strip()}"
    else:
        s_num = s

    # Clean thousands commas like 1,000,000
    s_num_clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s_num).replace(" ", "")
    if re.match(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/[+-]?\d+(?:\.\d+)?)?$", s_num_clean):
        try:
            frac = fractions.Fraction(s_num_clean)
            if frac.denominator == 1:
                return f"num:{frac.numerator}"
            return f"num:{frac.numerator}/{frac.denominator}"
        except Exception:
            pass

    return "txt:" + re.sub(r"\s+", " ", s).lower()


def extract_canonical_answer(text: str) -> str | None:
    """Extract canonical final answer from \\boxed{...}, explicit final answer markers, or short numeric/MCQ replies."""
    if not text or "```" in text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not cleaned:
        return None

    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        return canonicalize_answer_value(boxed)

    matches = list(FINAL_LINE_RE.finditer(cleaned))
    if matches:
        cand = matches[-1].group(1).strip()
        cval = canonicalize_answer_value(cand)
        if cval:
            return cval

    if len(cleaned) <= 100 and "\n" not in cleaned:
        cval = canonicalize_answer_value(cleaned)
        if cval and (cval.startswith(("num:", "mcq:"))):
            return cval
    return None


def extract_candidate_summary(resp: dict[str, Any], max_chars: int = 12000) -> dict[str, Any]:
    choices = resp.get("choices") or []
    if not choices:
        return {"content": "", "raw_content": "", "tool_calls": None, "finish_reason": None}
    msg = choices[0].get("message") or {}
    raw_content = (msg.get("content") or "").strip()
    content = raw_content
    if not content and msg.get("reasoning_content"):
        rc = str(msg["reasoning_content"]).strip()
        content = "[truncated inside thinking; tail of reasoning]\n" + rc[-2500:]
    tool_calls = msg.get("tool_calls")
    if len(content) > max_chars:
        content = content[: max_chars - 64] + "\n...[truncated for synthesis]..."
    return {
        "content": content,
        "raw_content": raw_content,
        "tool_calls": tool_calls,
        "finish_reason": choices[0].get("finish_reason"),
    }


def extract_responses_summary(resp: dict[str, Any], max_chars: int = 12000) -> dict[str, Any]:
    """Extract text (both raw_content and truncated content) and function_call items from a /v1/responses object."""
    out_items = resp.get("output") or []
    texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for it in out_items:
        if not isinstance(it, dict):
            continue
        itype = it.get("type")
        if itype == "message":
            for part in it.get("content") or []:
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    if part.get("text"):
                        texts.append(str(part["text"]))
        elif itype == "function_call":
            tool_calls.append(
                {
                    "id": it.get("id"),
                    "call_id": it.get("call_id"),
                    "function": {
                        "name": it.get("name"),
                        "arguments": it.get("arguments"),
                    },
                }
            )
    raw_content = "\n".join(texts).strip()
    content = raw_content
    if len(content) > max_chars:
        content = content[: max_chars - 64] + "\n...[truncated for synthesis]..."
    return {
        "content": content,
        "raw_content": raw_content,
        "tool_calls": tool_calls or None,
        "finish_reason": resp.get("status"),
    }


def candidates_agree(
    c1: dict[str, Any],
    c2: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True if c1 and c2 agree. STRICTLY forbids unverified consensus when ANY candidate contains code fences."""
    tc1, tc2 = c1.get("tool_calls"), c2.get("tool_calls")
    if tc1 or tc2:
        if not (tc1 and tc2) or len(tc1) != len(tc2):
            return False
        if tools and validate_tool_calls(tc1, tools):
            return False
        for a, b in zip(tc1, tc2):
            fa = a.get("function") or {}
            fb = b.get("function") or {}
            if fa.get("name") != fb.get("name"):
                return False
            try:
                ja = json.loads(fa.get("arguments") or "{}")
                jb = json.loads(fb.get("arguments") or "{}")
                if ja != jb:
                    return False
            except Exception:
                if (fa.get("arguments") or "").strip() != (fb.get("arguments") or "").strip():
                    return False
        return True

    raw1 = c1.get("raw_content") if c1.get("raw_content") is not None else (c1.get("content") or "")
    raw2 = c2.get("raw_content") if c2.get("raw_content") is not None else (c2.get("content") or "")
    # STRICTLY forbid unverified consensus whenever ANY candidate contains code fences
    if "```" in raw1 or "```" in raw2:
        return False

    n1 = normalize_for_consensus(raw1)
    n2 = normalize_for_consensus(raw2)
    if not n1 or not n2:
        return False
    if n1 == n2 and len(n1) <= 600:
        return True

    # Canonical final-answer consensus (\boxed{...}, normalized numbers/fractions, MCQ choice)
    a1 = extract_canonical_answer(raw1)
    a2 = extract_canonical_answer(raw2)
    if a1 and a2 and a1 == a2:
        return True
    return False


def is_short_factual_consensus(c1: dict[str, Any], c2: dict[str, Any], max_len: int = 400) -> bool:
    """Smart 2/2 early consensus check for Max on short non-code factual replies."""
    if c1.get("tool_calls") or c2.get("tool_calls"):
        return False
    raw1 = c1.get("raw_content") if c1.get("raw_content") is not None else (c1.get("content") or "")
    raw2 = c2.get("raw_content") if c2.get("raw_content") is not None else (c2.get("content") or "")
    if "```" in raw1 or "```" in raw2:
        return False
    n1 = normalize_for_consensus(raw1)
    n2 = normalize_for_consensus(raw2)
    if not n1 or not n2:
        return False
    if n1 == n2 and len(n1) <= max_len:
        return True
    if len(n1) <= max_len and len(n2) <= max_len:
        a1 = extract_canonical_answer(raw1)
        a2 = extract_canonical_answer(raw2)
        if a1 and a2 and a1 == a2:
            return True
    return False


def format_candidates_block(candidates: list[tuple[str, dict[str, Any]]]) -> str:
    parts: list[str] = []
    for idx, (lens, cand) in enumerate(candidates, 1):
        block = [f"### Candidate {idx} ({lens})"]
        if cand.get("content"):
            block.append(cand["content"])
        if cand.get("tool_calls"):
            compact_calls = []
            for tc in cand["tool_calls"]:
                fn = tc.get("function") or {}
                compact_calls.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
            block.append("Proposed tool_calls:\n```json\n" + json.dumps(compact_calls, ensure_ascii=False, indent=2) + "\n```")
        parts.append("\n".join(block))
    return "\n\n---\n\n".join(parts)


def find_best_passing_candidate(
    raw_responses: list[tuple[str, dict[str, Any]]],
    verifications: list[dict[str, Any] | None],
    sstar_results: list[dict[str, Any] | None] | None = None,
) -> tuple[int, dict[str, Any], dict[str, Any]] | None:
    """Return (1-based idx, raw_resp, verif) for best strictly Docker-PASSING candidate, preferring S*-passing."""
    if sstar_results:
        for idx, ((_, raw_resp), v, sr) in enumerate(zip(raw_responses, verifications, sstar_results), 1):
            if v and v.get("status") == "PASS" and sr and sr.get("ok"):
                return idx, raw_resp, v
    for idx, ((_, raw_resp), v) in enumerate(zip(raw_responses, verifications), 1):
        if v and v.get("status") == "PASS":
            return idx, raw_resp, v
    return None


def make_upstream_conn(parsed: urllib.parse.ParseResult, timeout: float) -> http.client.HTTPConnection:
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def is_grammar_limit_400(status: int, data: Any) -> bool:
    if status != 400:
        return False
    msg = ""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "")
        else:
            msg = str(data.get("message") or "")
    else:
        msg = str(data or "")
    low = msg.lower()
    return ("a grammar may be" in low) or ("grammar" in low and "512 kib" in low)


def relax_tools_for_grammar_limit(payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Strip strict:true from tools and relax tool_choice=required -> auto when >512 KiB grammar limit hits."""
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return payload, False
    out = copy.deepcopy(payload)
    changed = False
    for t in out["tools"]:
        if not isinstance(t, dict):
            continue
        if t.pop("strict", None):
            changed = True
        fn = t.get("function")
        if isinstance(fn, dict) and fn.pop("strict", None):
            changed = True
    tc = out.get("tool_choice")
    if tc == "required" or (isinstance(tc, dict) and tc.get("type") == "function"):
        out["tool_choice"] = "auto"
        changed = True
    return out, changed


def post_json(
    upstream: urllib.parse.ParseResult,
    path: str,
    payload: dict[str, Any],
    timeout: float,
    auth_header: str | None = None,
    stats: Stats | None = None,
    cancel_ctx: RequestCancel | None = None,
) -> tuple[int, dict[str, Any]]:
    if cancel_ctx is not None and cancel_ctx.is_cancelled():
        raise RequestCancelled(cancel_ctx.reason or "cancelled")
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Content-Length": str(len(body)),
    }
    if auth_header:
        headers["Authorization"] = auth_header
    conn = make_upstream_conn(upstream, timeout)
    if cancel_ctx is not None:
        cancel_ctx.register(conn)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {"error": {"message": raw.decode("utf-8", errors="replace"), "type": "upstream_error"}}
        status_code = resp.status
    except Exception:
        if cancel_ctx is not None and cancel_ctx.is_cancelled():
            raise RequestCancelled(cancel_ctx.reason or "cancelled")
        raise
    finally:
        if cancel_ctx is not None:
            cancel_ctx.unregister(conn)
        conn.close()
    if is_grammar_limit_400(status_code, data):
        relaxed, changed = relax_tools_for_grammar_limit(payload)
        if changed:
            if stats is not None:
                stats.inc("grammar_fallbacks")
            return post_json(upstream, path, relaxed, timeout, auth_header, stats=None, cancel_ctx=cancel_ctx)
    return status_code, data


def append_trailing_user_note(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    """KV-cache preserving injection: ONLY mutate msgs[-1] if msgs[-1]['role'] == 'user', else append a new trailing user message."""
    msgs = copy.deepcopy(messages)
    if msgs and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "user":
        c = msgs[-1].get("content")
        if isinstance(c, str):
            msgs[-1]["content"] = c + note
            return msgs
        if isinstance(c, list):
            msgs[-1]["content"] = c + [{"type": "text", "text": note}]
            return msgs
    msgs.append({"role": "user", "content": note.lstrip()})
    return msgs


def inject_lens(messages: list[dict[str, Any]], lens_instruction: str) -> list[dict[str, Any]]:
    return append_trailing_user_note(messages, f"\n\n[Internal reasoning angle: {lens_instruction}]")


def inject_responses_note(inp: Any, note: str) -> Any:
    """KV-cache preserving /v1/responses note injection: ONLY mutate items[-1] if it is a user item, else append."""
    if isinstance(inp, str):
        return inp + note
    if isinstance(inp, list):
        items = copy.deepcopy(inp)
        if items and isinstance(items[-1], dict) and items[-1].get("role") == "user":
            c = items[-1].get("content")
            if isinstance(c, str):
                items[-1]["content"] = c + note
                return items
            if isinstance(c, list):
                c.append({"type": "input_text", "text": note})
                return items
        items.append({"role": "user", "content": [{"type": "input_text", "text": note.lstrip()}]})
        return items
    return note.lstrip()


def aggregate_usage(usages: list[dict[str, Any] | None]) -> dict[str, int]:
    pt = ct = tt = 0
    for u in usages:
        if not isinstance(u, dict):
            continue
        pt += int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        ct += int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        tt += int(u.get("total_tokens") or 0)
    if tt == 0:
        tt = pt + ct
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}


def aggregate_responses_usage(usages: list[dict[str, Any] | None]) -> dict[str, int]:
    agg = aggregate_usage(usages)
    return {
        "input_tokens": agg["prompt_tokens"],
        "output_tokens": agg["completion_tokens"],
        "total_tokens": agg["total_tokens"],
    }


def compute_seed(req: dict[str, Any], offset: int, req_seed_base: int) -> int:
    caller_seed = req.get("seed")
    base = int(caller_seed) if caller_seed is not None else req_seed_base
    return ((base + offset) % 2147483646) + 1


def get_req_max_tokens(req: dict[str, Any], is_responses: bool = False) -> int | None:
    if is_responses:
        val = req.get("max_output_tokens")
    else:
        val = req["max_tokens"] if req.get("max_tokens") is not None else req.get("max_completion_tokens")
    return val if isinstance(val, int) else None


def extract_request_effort(req: dict[str, Any], is_responses: bool = False) -> str:
    if is_responses:
        r = req.get("reasoning")
        if isinstance(r, dict) and r.get("effort"):
            return str(r["effort"]).strip().lower()
    val = req.get("reasoning_effort")
    return str(val).strip().lower() if val is not None else ""


def is_trivial_utility_request(req: dict[str, Any], is_responses: bool = False) -> bool:
    """Bypass TTS for title generation, background warm passes (max_tokens==0), and tiny probes."""
    mt = get_req_max_tokens(req, is_responses=is_responses)
    if isinstance(mt, int) and mt <= 128:
        return True
    if not is_responses:
        msgs = req.get("messages") or []
        if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
            c = msgs[0].get("content")
            sys_txt = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
            if "concise title" in sys_txt.lower() or "session title" in sys_txt.lower():
                return True
    return False


def is_intermediate_tool_turn(req: dict[str, Any], is_responses: bool = False) -> bool:
    """True when the trailing item is a tool output (mid-loop agent step, not a fresh user ask)."""
    if is_responses:
        inp = req.get("input")
        if isinstance(inp, list) and inp:
            last = inp[-1]
            if isinstance(last, dict) and last.get("type") == "function_call_output":
                return True
        return False
    msgs = req.get("messages") or []
    if msgs and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "tool":
        return True
    return False


TOOL_ERROR_RE = re.compile(
    r"(?:"
    r"Traceback\s*\(most recent call last\)"
    r"|\bTraceback\b"
    r"|\bFAILED\b"
    r"|\bFAIL:"
    r"|(?i:\berror:)"
    r"|\bAssertionError\b"
    r"|\b(?:SyntaxError|TypeError|NameError|ValueError|RuntimeError|AttributeError|ImportError|ModuleNotFoundError|KeyError|IndexError|ZeroDivisionError)\b"
    r"|\bSegmentation fault\b"
    r"|\b(?:AddressSanitizer|UndefinedBehaviorSanitizer)\b"
    r"|\bpanic:"
    r"|\bfatal:"
    r"|(?i:(?:exit(?:ed|\s+status|\s+code)?|returncode)\s*(?:is|with|code|:|=)?\s*(?:code\s*)?[1-9]\d*)"
    r")"
)

BENIGN_ERROR_JSON_RE = re.compile(
    r'(?:"errors?"\s*:\s*(?:null|false|0|""|\[\])|\b0\s+errors?\b|\b0\s+failed\b)',
    re.I,
)


def _stringify_tool_content(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for p in val:
            if isinstance(p, dict):
                parts.append(str(p.get("text") or p.get("output") or ""))
            else:
                parts.append(str(p))
        return "\n".join(parts)
    if val is None:
        return ""
    return json.dumps(val, ensure_ascii=False)


def is_error_tool_output(req: dict[str, Any], is_responses: bool = False) -> bool:
    """Detect whether any trailing contiguous tool output contains a failure/traceback/error/nonzero exit."""
    trailing_texts: list[str] = []
    if is_responses:
        inp = req.get("input")
        if isinstance(inp, list):
            for it in reversed(inp):
                if isinstance(it, dict) and it.get("type") == "function_call_output":
                    trailing_texts.append(_stringify_tool_content(it.get("output")))
                else:
                    break
    else:
        msgs = req.get("messages") or []
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "tool":
                trailing_texts.append(_stringify_tool_content(m.get("content")))
            else:
                break

    for txt in trailing_texts:
        cleaned = BENIGN_ERROR_JSON_RE.sub("", txt)
        if TOOL_ERROR_RE.search(cleaned):
            return True
    return False


def resolve_effort_route(req: dict[str, Any], model: str, upstream_model: str, is_responses: bool = False) -> tuple[str, str]:
    """Return (route_mode, label)."""
    m = model.split("/", 1)[1] if model.startswith(("spark-deep/", "spark-pool-deepseek/")) else model
    if m == "dsv41-fast":
        return "passthrough", "alias:fast"
    if m == "dsv41-deep":
        return "deep", "alias:deep"
    if m == "dsv41-max":
        return "max", "alias:max"

    if is_trivial_utility_request(req, is_responses=is_responses):
        return "passthrough", "utility"

    effort = extract_request_effort(req, is_responses=is_responses)
    has_tools = bool(req.get("tools")) and req.get("tool_choice") != "none"
    mid_tool = has_tools and is_intermediate_tool_turn(req, is_responses=is_responses)

    if effort in ("xhigh", "max"):
        if mid_tool:
            if is_error_tool_output(req, is_responses=is_responses):
                tag = "Max" if effort == "max" else "Xhigh"
                return "diagnostic", f"{tag} · Failure Diagnostic TTS"
            return "passthrough", f"{effort}-tool-step->medium"
        if effort == "xhigh":
            return "deep", "Xhigh · Neon-Mode Deep"
        return "max", "Max · Neon-Mode Max"

    return "passthrough", f"effort:{effort or 'default'}"


class ProxyConfig:
    def __init__(
        self,
        upstream_url: str,
        upstream_model: str,
        deep_n: int = 3,
        max_n: int = 4,
        concurrency: int = 1,
        branch_max_tokens: int = 4096,
        timeout_s: float = 600.0,
        stream_progress: bool = True,
        verify_code: bool = True,
        py_image: str = "local/pytorch:26.07-py3",
        cpp_image: str = "local/pytorch:26.07-py3",
        fallback_py_image: str = "python:3.12-slim",
        health_timeout_s: float = 2.0,
        health_cache_ttl_s: float = 2.0,
        sse_keepalive_s: float = 15.0,
        sstar_enabled: bool = True,
        math_oracle_enabled: bool = True,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.upstream = urllib.parse.urlparse(self.upstream_url)
        self.upstream_model = upstream_model
        self.deep_n = max(2, min(deep_n, len(DEEP_LENSES)))
        self.max_n = max(2, min(max_n, len(DEEP_LENSES)))
        self.concurrency = max(1, concurrency)
        self.branch_max_tokens = branch_max_tokens
        self.timeout_s = timeout_s
        self.stream_progress = stream_progress
        self.verifier = SandboxVerifier(
            enabled=verify_code,
            py_image=py_image,
            cpp_image=cpp_image,
            fallback_py_image=fallback_py_image,
        )
        self.health_timeout_s = health_timeout_s
        self.health_cache_ttl_s = health_cache_ttl_s
        self.sse_keepalive_s = sse_keepalive_s
        self.sstar_enabled = sstar_enabled
        self.math_oracle_enabled = math_oracle_enabled
        self.stats = Stats()
        self._health_lock = threading.Lock()
        self._health_cache_ts: float = 0.0
        self._health_cache_ok: bool = False
        self._health_cache_info: Any = None

    def check_upstream_health(self, use_cache: bool = True) -> tuple[bool, Any]:
        now = time.monotonic()
        if use_cache:
            with self._health_lock:
                if self._health_cache_ts > 0.0 and (now - self._health_cache_ts) < self.health_cache_ttl_s:
                    return self._health_cache_ok, self._health_cache_info

        up_ok = False
        up_info: Any = None
        conn = make_upstream_conn(self.upstream, self.health_timeout_s)
        try:
            conn.request("GET", "/health")
            r = conn.getresponse()
            raw = r.read().decode("utf-8", errors="replace")
            up_ok = r.status == 200
            try:
                up_info = json.loads(raw)
            except Exception:
                up_info = raw
        except Exception as exc:
            up_info = str(exc)
        finally:
            conn.close()

        with self._health_lock:
            self._health_cache_ts = time.monotonic()
            self._health_cache_ok = up_ok
            self._health_cache_info = up_info
        return up_ok, up_info


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(cfg: ProxyConfig):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Suppress noisy GET /health access logs
            if getattr(self, "command", None) == "GET" and getattr(self, "path", "").split("?")[0] == "/health":
                return
            sys.stderr.write(f"[dsv41-deep] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, status: int, obj: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse_error(self, message: str, err_type: str = "upstream_error", is_responses: bool = False) -> None:
            try:
                if is_responses:
                    ev = {"type": "error", "error": {"message": message, "type": err_type}}
                    self.wfile.write(f"event: error\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                else:
                    ev = {"error": {"message": message, "type": err_type}}
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 0:
                return self.rfile.read(length)
            return b""

        def _passthrough(
            self,
            method: str,
            body: bytes,
            override_model: str | None = None,
            override_effort: str | None = None,
            is_responses: bool = False,
        ) -> None:
            cfg.stats.inc("passthrough_total")
            req_data: dict[str, Any] | None = None
            if method == "POST" and body:
                try:
                    parsed_body = json.loads(body.decode("utf-8"))
                    if isinstance(parsed_body, dict):
                        req_data = parsed_body
                        modified = False
                        if override_model:
                            req_data["model"] = override_model
                            modified = True
                        if override_effort:
                            if is_responses:
                                r = req_data.get("reasoning") if isinstance(req_data.get("reasoning"), dict) else {}
                                r = dict(r)
                                r["effort"] = override_effort
                                req_data["reasoning"] = r
                            else:
                                req_data["reasoning_effort"] = override_effort
                            modified = True
                        if not is_responses and req_data.get("seed") is None:
                            req_data["seed"] = random.randint(1, 2147483647)
                            modified = True
                        if modified:
                            body = json.dumps(req_data, ensure_ascii=False).encode("utf-8")
                except Exception:
                    req_data = None

            headers_sent = False
            is_sse = False
            relaxed_once = False
            cur_body = body

            while True:
                conn = make_upstream_conn(cfg.upstream, cfg.timeout_s)
                try:
                    fwd_headers: dict[str, str] = {}
                    for k, v in self.headers.items():
                        kl = k.lower()
                        if kl in ("host", "content-length", "connection", "transfer-encoding"):
                            continue
                        fwd_headers[k] = v
                    if cur_body:
                        fwd_headers["Content-Length"] = str(len(cur_body))
                    conn.request(method, self.path, body=cur_body if cur_body else None, headers=fwd_headers)
                    resp = conn.getresponse()

                    # Check >512 KiB grammar limit 400 BEFORE sending headers to client
                    if resp.status == 400 and req_data is not None and not relaxed_once:
                        err_raw = resp.read()
                        try:
                            err_obj = json.loads(err_raw.decode("utf-8"))
                        except Exception:
                            err_obj = err_raw.decode("utf-8", errors="replace")
                        if is_grammar_limit_400(400, err_obj):
                            relaxed, changed = relax_tools_for_grammar_limit(req_data)
                            if changed:
                                cfg.stats.inc("grammar_fallbacks")
                                req_data = relaxed
                                cur_body = json.dumps(req_data, ensure_ascii=False).encode("utf-8")
                                relaxed_once = True
                                continue
                        headers_sent = True
                        self.send_response(400)
                        for k, v in resp.getheaders():
                            kl = k.lower()
                            if kl in ("transfer-encoding", "connection", "content-length"):
                                continue
                            self.send_header(k, v)
                        self.send_header("Content-Length", str(len(err_raw)))
                        self.end_headers()
                        self.wfile.write(err_raw)
                        return

                    is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
                    headers_sent = True
                    self.send_response(resp.status)
                    has_len = False
                    for k, v in resp.getheaders():
                        kl = k.lower()
                        if kl in ("transfer-encoding", "connection"):
                            continue
                        if kl == "content-length":
                            has_len = True
                        self.send_header(k, v)
                    if is_sse:
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                            if not chunk:
                                break
                            try:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                cfg.stats.inc("cancelled_requests")
                                return
                    else:
                        data = resp.read()
                        if not has_len:
                            self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    return
                except Exception as exc:
                    cfg.stats.inc("errors_total")
                    if not headers_sent:
                        self._send_json(502, {"error": {"message": f"upstream error: {exc}", "type": "upstream_error"}})
                    elif is_sse:
                        self._send_sse_error(f"upstream stream error: {exc}", is_responses=is_responses)
                    return
                finally:
                    conn.close()

        def do_GET(self) -> None:
            route = self.path.split("?")[0]
            if route == "/health":
                up_ok, up_info = cfg.check_upstream_health(use_cache=False)
                self._send_json(
                    200 if up_ok else 503,
                    {
                        "status": "ok" if up_ok else "upstream_unavailable",
                        "version": VERSION,
                        "upstream": cfg.upstream_url,
                        "upstream_model": cfg.upstream_model,
                        "upstream_health": up_info,
                        "features": {
                            "stream_progress": cfg.stream_progress,
                            "live_thinking_gated_content": True,
                            "sandbox_verify": cfg.verifier.enabled,
                            "asan_ubsan": cfg.verifier.use_asan,
                            "sstar_test_synthesis": cfg.sstar_enabled and cfg.verifier.enabled,
                            "math_oracle": cfg.math_oracle_enabled and cfg.verifier.enabled,
                            "tool_schema_validator": True,
                            "post_synth_self_repair": cfg.verifier.enabled,
                            "self_repair_rollback": True,
                            "max_factual_consensus": True,
                            "failure_diagnostic_tts": True,
                            "responses_api_streaming_parity": True,
                            "client_cancel_keepalive": True,
                            "concurrency": cfg.concurrency,
                        },
                        "modes": {
                            "none/minimal/low/medium": "passthrough T=1",
                            "high": "passthrough Looped v2 T=3 -> FAST_T1",
                            "xhigh/max (clean mid-tool)": "passthrough medium T=1",
                            "xhigh/max (error mid-tool)": "Failure Diagnostic TTS (N=2: root_cause vs alternative_hypothesis)",
                            "xhigh": f"Neon-Mode Deep (N={cfg.deep_n}, C={cfg.concurrency} + async verify + S* + Math Oracle + Self-Repair w/ rollback)",
                            "max": f"Neon-Mode Max (N={cfg.max_n}, C={cfg.concurrency} + smart 2/2 + S* + Math Oracle + KV Critic + Self-Repair w/ rollback)",
                        },
                        "stats": cfg.stats.snapshot(),
                    },
                )
                return

            if route == "/v1/models":
                up_ok, _ = cfg.check_upstream_health(use_cache=True)
                if not up_ok:
                    self._send_json(
                        503,
                        {"error": {"message": "upstream model server unavailable", "type": "service_unavailable"}},
                    )
                    return
                now = int(time.time())
                models = [
                    {
                        "id": cfg.upstream_model,
                        "object": "model",
                        "created": now,
                        "owned_by": "local-spark",
                        "context_length": 1048576,
                        "max_model_len": 1048576,
                    },
                ]
                self._send_json(200, {"object": "list", "data": models})
                return

            self._passthrough("GET", b"")

        def do_POST(self) -> None:
            cfg.stats.inc("requests_total")
            body = self._read_body()
            route = self.path.split("?")[0]
            if route not in ("/v1/chat/completions", "/v1/responses"):
                self._passthrough("POST", body)
                return

            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "invalid_request_error"}})
                return

            orig_model = str(req.get("model") or cfg.upstream_model)
            is_resp = route == "/v1/responses"
            route_mode, route_label = resolve_effort_route(req, orig_model, cfg.upstream_model, is_responses=is_resp)
            if route_mode == "passthrough":
                override_m = cfg.upstream_model if orig_model.endswith("dsv41-fast") else None
                override_e = "medium" if route_label.endswith("->medium") else None
                self._passthrough("POST", body, override_model=override_m, override_effort=override_e, is_responses=is_resp)
                return

            effort = extract_request_effort(req, is_responses=is_resp)
            is_diag = route_mode == "diagnostic"
            if is_diag:
                cfg.stats.inc("diagnostic_tts_total")
                if effort == "max":
                    cfg.stats.inc("effort_max_total")
                else:
                    cfg.stats.inc("effort_xhigh_total")
                tts_mode = "dsv41-max" if effort == "max" else "dsv41-deep"
            elif route_mode == "max":
                cfg.stats.inc("effort_max_total")
                tts_mode = "dsv41-max"
            else:
                cfg.stats.inc("effort_xhigh_total")
                tts_mode = "dsv41-deep"

            if is_resp:
                self._handle_responses_tts(
                    req,
                    mode=tts_mode,
                    response_model=orig_model,
                    progress_label=route_label,
                    diagnostic=is_diag,
                )
            else:
                self._handle_chat_tts(
                    req,
                    mode=tts_mode,
                    response_model=orig_model,
                    progress_label=route_label,
                    diagnostic=is_diag,
                )

        # ---------- Shared S* Test Synthesis & SymPy Math Oracle Runners ----------

        def _run_sstar_synthesis(
            self,
            is_responses: bool,
            user_prompt: str,
            target_lang: str,
            candidates: list[tuple[str, dict[str, Any]]],
            bundles: list[dict[str, Any] | None],
            eligible_idxs: list[int],
            auth_header: str | None,
            req: dict[str, Any],
            req_seed_base: int,
            usages: list[dict[str, Any] | None],
            cancel_ctx: RequestCancel,
        ) -> tuple[dict[str, Any] | None, list[dict[str, Any] | None]]:
            if cancel_ctx.is_cancelled():
                return None, []
            i1, i2 = eligible_idxs[0], eligible_idxs[1]
            c1_code = (bundles[i1] or {}).get("code", "")[:4000]
            c2_code = (bundles[i2] or {}).get("code", "")[:4000]
            if target_lang == "python":
                iface_hint = (
                    "Assume the candidate implementation is saved as `/tmp/cand_impl.py`. "
                    "Import the target function(s)/class(es) from `cand_impl` (e.g., `from cand_impl import ...`), "
                    "write crisp deterministic `assert` tests (core + edge cases + distinguishing tests between Candidate 1 & Candidate 2), "
                    "and print a brief pass summary."
                )
            else:
                hdr = "cand_impl.hpp" if target_lang == "cpp" else "cand_impl.h"
                iface_hint = (
                    f'Assume the candidate implementation (with any existing main renamed) is available via `#include "{hdr}"`. '
                    "Write a standalone `int main()` test driver using `assert` (core + edge cases + distinguishing tests between Candidate 1 & Candidate 2) returning 0 on success."
                )
            prompt = (
                f"Task:\n{user_prompt[:2000]}\n\n"
                f"Candidate 1 ({target_lang}):\n```{target_lang}\n{c1_code}\n```\n\n"
                f"Candidate 2 ({target_lang}):\n```{target_lang}\n{c2_code}\n```\n\n"
                f"{iface_hint}"
            )
            seed = compute_seed(req, 601, req_seed_base)
            if is_responses:
                s_req: dict[str, Any] = {
                    "model": cfg.upstream_model,
                    "stream": False,
                    "temperature": 0.20,
                    "seed": seed,
                    "reasoning": {"effort": "medium"},
                    "max_output_tokens": 1536,
                    "instructions": SSTAR_TEST_SYSTEM,
                    "input": prompt,
                }
                st, data = post_json(
                    cfg.upstream, "/v1/responses", s_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                if st != 200:
                    return None, []
                usages.append(data.get("usage"))
                raw_text = extract_responses_summary(data, max_chars=16384).get("raw_content") or ""
            else:
                s_req = {
                    "model": cfg.upstream_model,
                    "stream": False,
                    "temperature": 0.20,
                    "seed": seed,
                    "reasoning_effort": "medium",
                    "thinking_budget": 512,
                    "max_tokens": 1536,
                    "messages": [
                        {"role": "system", "content": SSTAR_TEST_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                }
                st, data = post_json(
                    cfg.upstream, "/v1/chat/completions", s_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                if st != 200:
                    return None, []
                usages.append(data.get("usage"))
                raw_text = extract_candidate_summary(data, max_chars=16384).get("raw_content") or ""

            harness_code = extract_sstar_harness(raw_text, target_lang)
            if not harness_code:
                return None, []

            sstar_results: list[dict[str, Any] | None] = [None] * len(candidates)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(eligible_idxs), 4)) as ex:
                fut_map = {
                    ex.submit(cfg.verifier.verify_with_harness, bundles[idx], harness_code): idx
                    for idx in eligible_idxs
                    if bundles[idx] is not None
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    sstar_results[fut_map[fut]] = fut.result()

            if is_sstar_harness_broken(sstar_results):
                return None, []

            cfg.stats.inc("sstar_syntheses_run")
            any_passed = any(r and r.get("ok") for r in sstar_results)
            return {"lang": target_lang, "code": harness_code, "any_passed": any_passed}, sstar_results

        def _run_math_oracle(
            self,
            is_responses: bool,
            user_prompt: str,
            candidates: list[tuple[str, dict[str, Any]]],
            auth_header: str | None,
            req: dict[str, Any],
            req_seed_base: int,
            usages: list[dict[str, Any] | None],
            cancel_ctx: RequestCancel,
        ) -> str:
            if cancel_ctx.is_cancelled():
                return ""
            cfg.stats.inc("math_oracles_run")
            ans_summary = []
            for idx, (_, c) in enumerate(candidates, 1):
                ca = extract_canonical_answer(c.get("raw_content") or c.get("content") or "") or "(no canonical box)"
                ans_summary.append(f"Candidate {idx}: {ca}")
            prompt = (
                f"Problem:\n{user_prompt[:3000]}\n\n"
                f"Disagreeing candidate answers:\n" + "\n".join(ans_summary) + "\n\n"
                "Write a short standalone Python script using sympy/mpmath/fractions/math/numpy/scipy "
                "to compute and print the exact verified answer."
            )
            seed = compute_seed(req, 651, req_seed_base)
            if is_responses:
                o_req: dict[str, Any] = {
                    "model": cfg.upstream_model,
                    "stream": False,
                    "temperature": 0.10,
                    "seed": seed,
                    "reasoning": {"effort": "medium"},
                    "max_output_tokens": 1536,
                    "instructions": MATH_ORACLE_SYSTEM,
                    "input": prompt,
                }
                st, data = post_json(
                    cfg.upstream, "/v1/responses", o_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                if st != 200:
                    return ""
                usages.append(data.get("usage"))
                raw_text = extract_responses_summary(data, max_chars=12000).get("raw_content") or ""
            else:
                o_req = {
                    "model": cfg.upstream_model,
                    "stream": False,
                    "temperature": 0.10,
                    "seed": seed,
                    "reasoning_effort": "medium",
                    "thinking_budget": 512,
                    "max_tokens": 1536,
                    "messages": [
                        {"role": "system", "content": MATH_ORACLE_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                }
                st, data = post_json(
                    cfg.upstream, "/v1/chat/completions", o_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                if st != 200:
                    return ""
                usages.append(data.get("usage"))
                raw_text = extract_candidate_summary(data, max_chars=12000).get("raw_content") or ""

            script = extract_sstar_harness(raw_text, "python")
            if not script:
                return ""
            safety = analyze_python_ast_safety(script)
            if not safety["safe_to_run"]:
                return ""
            res = cfg.verifier.verify_snippet("python", script, force_exec=True)
            if res and res.get("status") == "PASS" and res.get("stdout", "").strip():
                cfg.stats.inc("math_oracles_succeeded")
                return format_math_oracle_block(script, res)
            return ""

        # ---------- Live-Thinking, Gated-Content Upstream Streaming Helper (Chat) ----------

        def _stream_chat_synthesis_gated(
            self,
            synth_req: dict[str, Any],
            out_model: str,
            auth_header: str | None,
            stream_id: str,
            stream_created: int,
            open_sse_cb: Any,
            sse_lock: threading.Lock,
            sent_role_ref: list[bool],
            cancel_ctx: RequestCancel,
            emit_thinking_live: bool = True,
        ) -> tuple[int, dict[str, Any]]:
            """Stream /v1/chat/completions from upstream: forward delta.reasoning_content LIVE while gating content/tool_calls."""
            cur_req = copy.deepcopy(synth_req)
            cur_req["stream"] = True
            cur_req["stream_options"] = {"include_usage": True}
            relaxed_once = False

            while True:
                if cancel_ctx.is_cancelled():
                    raise RequestCancelled(cancel_ctx.reason or "cancelled")
                body = json.dumps(cur_req, ensure_ascii=False).encode("utf-8")
                headers = {
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "Content-Length": str(len(body)),
                }
                if auth_header:
                    headers["Authorization"] = auth_header
                conn = make_upstream_conn(cfg.upstream, cfg.timeout_s)
                cancel_ctx.register(conn)
                try:
                    conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
                    resp = conn.getresponse()
                    if resp.status != 200:
                        raw = resp.read()
                        try:
                            err_obj = json.loads(raw.decode("utf-8"))
                        except Exception:
                            err_obj = {"error": {"message": raw.decode("utf-8", errors="replace"), "type": "upstream_error"}}
                        if not relaxed_once and is_grammar_limit_400(resp.status, err_obj):
                            relaxed, changed = relax_tools_for_grammar_limit(cur_req)
                            if changed:
                                cfg.stats.inc("grammar_fallbacks")
                                cur_req = relaxed
                                relaxed_once = True
                                continue
                        return resp.status, err_obj

                    content_parts: list[str] = []
                    reasoning_parts: list[str] = []
                    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
                    finish_reason: str | None = None
                    final_usage: dict[str, Any] | None = None

                    while True:
                        if cancel_ctx.is_cancelled():
                            raise RequestCancelled(cancel_ctx.reason or "cancelled")
                        line = resp.readline()
                        if not line:
                            break
                        if not line.startswith(b"data: "):
                            continue
                        payload_raw = line[6:].strip()
                        if not payload_raw or payload_raw == b"[DONE]":
                            if payload_raw == b"[DONE]":
                                break
                            continue
                        try:
                            obj = json.loads(payload_raw.decode("utf-8"))
                        except Exception:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        if isinstance(obj.get("usage"), dict):
                            final_usage = obj["usage"]
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        ch = choices[0]
                        if ch.get("finish_reason") is not None:
                            finish_reason = ch["finish_reason"]
                        delta = ch.get("delta") or {}
                        rc = delta.get("reasoning_content")
                        if rc:
                            reasoning_parts.append(str(rc))
                            if emit_thinking_live:
                                with sse_lock:
                                    open_sse_cb()
                                    out_delta: dict[str, Any] = {"reasoning_content": str(rc)}
                                    if not sent_role_ref[0]:
                                        out_delta["role"] = "assistant"
                                        sent_role_ref[0] = True
                                    chunk = {
                                        "id": stream_id,
                                        "object": "chat.completion.chunk",
                                        "created": stream_created,
                                        "model": out_model,
                                        "choices": [{"index": 0, "delta": out_delta, "finish_reason": None}],
                                    }
                                    try:
                                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                                        self.wfile.flush()
                                    except (BrokenPipeError, ConnectionResetError, OSError):
                                        cancel_ctx.cancel("client_disconnected")
                                        raise RequestCancelled("client_disconnected")
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
                        if isinstance(delta.get("tool_calls"), list):
                            for tc_delta in delta["tool_calls"]:
                                if not isinstance(tc_delta, dict):
                                    continue
                                tidx = int(tc_delta.get("index", 0))
                                slot = tool_calls_by_idx.setdefault(
                                    tidx,
                                    {
                                        "id": tc_delta.get("id") or f"call_{tidx}",
                                        "type": tc_delta.get("type") or "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc_delta.get("id"):
                                    slot["id"] = tc_delta["id"]
                                if tc_delta.get("type"):
                                    slot["type"] = tc_delta["type"]
                                fn_d = tc_delta.get("function") or {}
                                if fn_d.get("name"):
                                    slot["function"]["name"] += str(fn_d["name"])
                                if fn_d.get("arguments"):
                                    slot["function"]["arguments"] += str(fn_d["arguments"])

                    assembled_tcs = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)] if tool_calls_by_idx else None
                    assembled_content = "".join(content_parts)
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": assembled_content if (assembled_content or not assembled_tcs) else None,
                    }
                    if reasoning_parts:
                        msg["reasoning_content"] = "".join(reasoning_parts)
                    if assembled_tcs:
                        msg["tool_calls"] = assembled_tcs
                    assembled_resp: dict[str, Any] = {
                        "id": stream_id,
                        "object": "chat.completion",
                        "created": stream_created,
                        "model": out_model,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason or "stop"}],
                    }
                    if final_usage:
                        assembled_resp["usage"] = final_usage
                    return 200, assembled_resp
                except RequestCancelled:
                    raise
                except Exception:
                    if cancel_ctx.is_cancelled():
                        raise RequestCancelled(cancel_ctx.reason or "cancelled")
                    raise
                finally:
                    cancel_ctx.unregister(conn)
                    conn.close()

        # ---------- /v1/chat/completions Post-Synth Verification, Tool Validation & Self-Repair ----------

        def _post_synth_verify_and_repair_chat(
            self,
            orig_req: dict[str, Any],
            messages: list[dict[str, Any]],
            synth_resp: dict[str, Any],
            raw_responses: list[tuple[str, dict[str, Any]]],
            verifications: list[dict[str, Any] | None],
            sstar_harness: dict[str, Any] | None,
            sstar_results: list[dict[str, Any] | None],
            user_prompt: str,
            auth_header: str | None,
            thinking_disabled: bool,
            req_max_tokens: int | None,
            req_seed_base: int,
            plabel: str,
            usages: list[dict[str, Any] | None],
            sse_progress_cb: Any,
            do_verify: bool,
            stream_out: bool,
            out_model: str,
            stream_id: str,
            stream_created: int,
            open_sse_cb: Any,
            sse_lock: threading.Lock,
            sent_role_ref: list[bool],
            cancel_ctx: RequestCancel,
        ) -> tuple[dict[str, Any], str, str]:
            """Verify final synthesized tool_calls or code (untruncated + S* harness); self-repair with rollback."""
            synth_cand = extract_candidate_summary(synth_resp, max_chars=24000)
            synth_tcs = synth_cand.get("tool_calls")
            tools = orig_req.get("tools") if orig_req.get("tool_choice") != "none" else None

            # 1. Local <1ms JSON-Schema Tool-Call Validation & Repair (if final emitted tool_calls)
            if synth_tcs and tools:
                tc_errs = validate_tool_calls(synth_tcs, tools)
                if not tc_errs:
                    return synth_resp, "tools:PASS", "none"
                cfg.stats.inc("tool_validations_failed")
                cfg.stats.inc("self_repairs_triggered")
                sse_progress_cb(
                    f"🔧 [{plabel}] Tool-Call Schema Validator: обнаружена ошибка схемы ({tc_errs[0]}) — ремонт..."
                )
                repair_req = copy.deepcopy(orig_req)
                repair_req["model"] = cfg.upstream_model
                repair_req["stream"] = False
                repair_req.pop("stream_options", None)
                repair_req.pop("max_completion_tokens", None)
                repair_req["temperature"] = 0.10
                repair_req["seed"] = compute_seed(orig_req, 1005, req_seed_base)
                if not thinking_disabled:
                    repair_req["reasoning_effort"] = "medium"
                    repair_req["thinking_budget"] = 1024
                    repair_req["max_tokens"] = min(max((req_max_tokens or cfg.branch_max_tokens) + 1024, 4096), MAX_TOKENS)
                repair_msgs = copy.deepcopy(messages)
                repair_msgs.append({"role": "assistant", "content": synth_cand.get("content") or "", "tool_calls": synth_tcs})
                repair_msgs.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Internal tool-call repair — {TOOL_REPAIR_SYSTEM}]\n\n"
                            "Validation errors:\n- " + "\n- ".join(tc_errs)
                        ),
                    }
                )
                repair_req["messages"] = repair_msgs
                r_st, r_data = post_json(
                    cfg.upstream, "/v1/chat/completions", repair_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                if r_st == 200:
                    usages.append(r_data.get("usage"))
                    r_cand = extract_candidate_summary(r_data)
                    r_tcs = r_cand.get("tool_calls")
                    if r_tcs:
                        r_errs = validate_tool_calls(r_tcs, tools)
                        if not r_errs:
                            cfg.stats.inc("tool_repairs_fixed")
                            cfg.stats.inc("self_repairs_fixed")
                            sse_progress_cb(f"✅ [{plabel}] Tool-Call ремонт успешен — схема валидна")
                            return r_data, "tools:PASS", "fixed"
                        if len(r_errs) < len(tc_errs):
                            return r_data, "tools:FAIL", "attempted"
                return synth_resp, "tools:FAIL", "rollback_synth"

            # 2. Untruncated Docker Code Verification (+ S* harness re-verification)
            if not do_verify or synth_tcs:
                return synth_resp, "skipped", "none"

            synth_raw = synth_cand.get("raw_content") or ""
            v1, b1 = verify_text_code(cfg.verifier, synth_raw, cfg.stats, user_prompt=user_prompt)
            if v1 is None:
                return synth_resp, "skipped", "none"

            v1_status = v1.get("status") or ("PASS" if v1["ok"] else "FAIL")
            sstar_v1: dict[str, Any] | None = None
            if v1["ok"] and sstar_harness and b1 and b1["lang"] == sstar_harness["lang"]:
                sstar_v1 = cfg.verifier.verify_with_harness(b1, sstar_harness["code"])
                # Ignore synthetic harness failure if the harness itself broke on synth
                if sstar_v1 and sstar_v1.get("status") in (
                    "HARNESS_ERROR", "HARNESS_SYNTAX_ERROR", "HARNESS_IMPORT_ERROR", "HARNESS_SYMBOL_ERROR", "HARNESS_COMPILE_ERROR"
                ):
                    sstar_v1 = None

            sstar_failed = bool(sstar_v1 is not None and not sstar_v1["ok"])
            if v1["ok"] and not sstar_failed:
                if v1_status == "PASS":
                    extra = " + S* PASS" if sstar_v1 else ""
                    sse_progress_cb(
                        f"✅ [{plabel}] Финальный код верифицирован в Docker ({v1['lang']}/{v1['mode']}{extra}, {v1['elapsed_ms']} ms)"
                    )
                else:
                    sse_progress_cb(
                        f"ℹ️ [{plabel}] Финальный код: {v1['lang']}:{v1_status} ({v1['mode']}, без ложного Self-Repair)"
                    )
                return synth_resp, f"{v1['lang']}:{v1_status}", "none"

            # Trigger 1 targeted Self-Repair pass
            cfg.stats.inc("self_repairs_triggered")
            fail_reason = (
                f"S* test harness (exit={sstar_v1['returncode']})"
                if (v1["ok"] and sstar_v1)
                else f"{v1['lang']}/{v1['mode']} (exit={v1['returncode']})"
            )
            sse_progress_cb(f"🔧 [{plabel}] Self-Repair: ошибка {fail_reason} — точечное исправление...")

            repair_req = copy.deepcopy(orig_req)
            repair_req["model"] = cfg.upstream_model
            repair_req.pop("stream_options", None)
            repair_req.pop("max_completion_tokens", None)
            repair_req["temperature"] = 0.15
            repair_req["seed"] = compute_seed(orig_req, 1001, req_seed_base)
            if not thinking_disabled:
                repair_req["reasoning_effort"] = "high"
                r_think_cap = 2048
                req_tb = orig_req.get("thinking_budget")
                repair_req["thinking_budget"] = min(int(req_tb), r_think_cap) if req_tb is not None else r_think_cap
                base_mt = req_max_tokens if isinstance(req_max_tokens, int) else cfg.branch_max_tokens
                repair_req["max_tokens"] = min(max(base_mt + r_think_cap, 5120), MAX_TOKENS)

            repair_msgs = copy.deepcopy(messages)
            repair_msgs.append({"role": "assistant", "content": synth_raw[:24000]})
            repair_msgs.append(
                {
                    "role": "user",
                    "content": f"[Internal precision repair pass — {SELF_REPAIR_SYSTEM}]\n\n{build_self_repair_note(v1, sstar_fail=sstar_v1 if sstar_failed else None)}",
                }
            )
            repair_req["messages"] = repair_msgs

            if stream_out:
                r_status, r_data = self._stream_chat_synthesis_gated(
                    synth_req=repair_req,
                    out_model=out_model,
                    auth_header=auth_header,
                    stream_id=stream_id,
                    stream_created=stream_created,
                    open_sse_cb=open_sse_cb,
                    sse_lock=sse_lock,
                    sent_role_ref=sent_role_ref,
                    cancel_ctx=cancel_ctx,
                    emit_thinking_live=True,
                )
            else:
                repair_req["stream"] = False
                r_status, r_data = post_json(
                    cfg.upstream, "/v1/chat/completions", repair_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )

            best_passing = find_best_passing_candidate(raw_responses, verifications, sstar_results)

            def _rollback_or_keep(r_resp: dict[str, Any] | None, v2_res: dict[str, Any] | None, r_dropped_code: bool) -> tuple[dict[str, Any], str, str]:
                # 1. Prefer any Docker-PASSING branch candidate from Wave 1/2!
                if best_passing is not None:
                    bp_idx, bp_resp, bp_v = best_passing
                    cfg.stats.inc("self_repairs_rollbacked")
                    sse_progress_cb(
                        f"↩️ [{plabel}] Self-Repair не прошёл — откат к верифицированному кандидату #{bp_idx} ({bp_v['lang']}:PASS)"
                    )
                    return copy.deepcopy(bp_resp), f"{bp_v['lang']}:PASS", "rollback_candidate"
                # 2. Never blindly overwrite with a regression (code dropped or basic verify regressed)
                if r_resp is None or r_dropped_code or (v1["ok"] and (v2_res is None or not v2_res["ok"])):
                    cfg.stats.inc("self_repairs_rollbacked")
                    sse_progress_cb(f"↩️ [{plabel}] Self-Repair не улучшил результат — сохраняем синтезированный ответ")
                    return synth_resp, f"{v1['lang']}:{'PASS' if v1['ok'] else 'FAIL'}", "rollback_synth"
                v2_tag = f"{v2_res['lang']}:{v2_res.get('status', 'FAIL')}" if v2_res else "skipped"
                sse_progress_cb(f"⚠️ [{plabel}] Self-Repair завершён ({v2_tag})")
                return r_resp, v2_tag, "attempted"

            if r_status != 200:
                return _rollback_or_keep(None, None, True)

            usages.append(r_data.get("usage"))
            r_cand = extract_candidate_summary(r_data, max_chars=24000)
            r_raw = r_cand.get("raw_content") or ""
            if not r_raw:
                return _rollback_or_keep(None, None, True)

            v2, b2 = verify_text_code(cfg.verifier, r_raw, cfg.stats, user_prompt=user_prompt)
            if v2 is None:
                # Repair dropped verifiable code!
                return _rollback_or_keep(r_data, None, True)

            sstar_v2_ok = True
            if v2["ok"] and sstar_harness and b2 and b2["lang"] == sstar_harness["lang"]:
                sstar_v2 = cfg.verifier.verify_with_harness(b2, sstar_harness["code"])
                if sstar_v2 is not None and not sstar_v2["ok"] and sstar_v2.get("status") not in (
                    "HARNESS_ERROR", "HARNESS_SYNTAX_ERROR", "HARNESS_IMPORT_ERROR", "HARNESS_SYMBOL_ERROR", "HARNESS_COMPILE_ERROR"
                ):
                    sstar_v2_ok = False

            if v2["ok"] and sstar_v2_ok:
                cfg.stats.inc("self_repairs_fixed")
                v2_st = v2.get("status") or "PASS"
                sse_progress_cb(
                    f"✅ [{plabel}] Self-Repair успешен — исправленный код прошёл Docker ({v2['lang']}/{v2['mode']}, {v2['elapsed_ms']} ms)"
                )
                return r_data, f"{v2['lang']}:{v2_st}", "fixed"

            return _rollback_or_keep(r_data, v2, False)

        # ---------- /v1/chat/completions Test-Time Scaling ----------

        def _handle_chat_tts(
            self,
            req: dict[str, Any],
            mode: str,
            response_model: str | None = None,
            progress_label: str | None = None,
            diagnostic: bool = False,
        ) -> None:
            t0 = time.monotonic()
            is_max = (mode == "dsv41-max") and not diagnostic
            out_model = response_model or mode
            plabel = progress_label or mode
            cfg.stats.inc("max_total" if is_max else "deep_total")
            stream_out = bool(req.get("stream"))
            auth_header = self.headers.get("Authorization")
            messages = req.get("messages") or []
            tools = req.get("tools")
            has_tools = bool(tools) and req.get("tool_choice") != "none"
            user_prompt = extract_user_prompt_text(req, is_responses=False)
            req_seed_base = random.randint(1, 2000000000)

            progress_hdr = (self.headers.get("X-DSV41-Progress") or "").strip().lower()
            emit_progress = cfg.stream_progress and progress_hdr not in ("0", "false", "off")
            verify_hdr = (self.headers.get("X-DSV41-Verify") or "").strip().lower()
            # Removed has_tools blackout: Docker verify is gated per-candidate/synth on actual tool_calls!
            do_verify = cfg.verifier.enabled and verify_hdr not in ("0", "false", "off")
            sstar_hdr = (self.headers.get("X-DSV41-SStar") or "").strip().lower()
            do_sstar = do_verify and cfg.sstar_enabled and (not diagnostic) and sstar_hdr not in ("0", "false", "off")
            oracle_hdr = (self.headers.get("X-DSV41-Oracle") or "").strip().lower()
            do_oracle = do_verify and cfg.math_oracle_enabled and (not diagnostic) and oracle_hdr not in ("0", "false", "off")

            if diagnostic:
                lenses = DIAGNOSTIC_LENSES
            else:
                n_branches = cfg.max_n if is_max else cfg.deep_n
                if has_tools:
                    n_branches = min(n_branches, 3 if is_max else 2)
                req_mt = get_req_max_tokens(req, is_responses=False)
                if isinstance(req_mt, int) and req_mt <= 256 and not is_max:
                    n_branches = min(n_branches, 2)
                lenses = DEEP_LENSES[:n_branches]

            req_max_tokens = get_req_max_tokens(req, is_responses=False)
            cancel_ctx = RequestCancel(stats=cfg.stats)
            sse_opened = False
            sse_lock = threading.Lock()
            stream_id = f"chatcmpl-{mode}-{int(time.time() * 1000)}-{secrets.token_hex(3)}"
            stream_created = int(time.time())
            sent_role_ref = [False]
            keepalive: SSEKeepalive | None = None

            def write_raw_sse(data_bytes: bytes) -> None:
                self.wfile.write(data_bytes)
                self.wfile.flush()

            def open_sse() -> None:
                nonlocal sse_opened, keepalive
                if sse_opened:
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-DSV41-Mode", mode)
                self.end_headers()
                sse_opened = True
                if stream_out and keepalive is None:
                    keepalive = SSEKeepalive(
                        write_raw_sse,
                        sse_lock,
                        cancel_ctx,
                        interval_s=cfg.sse_keepalive_s,
                        client_sock=getattr(self, "connection", None),
                    )
                    keepalive.start()

            def sse_progress(msg: str) -> None:
                if not stream_out or cancel_ctx.is_cancelled():
                    return
                with sse_lock:
                    if cancel_ctx.is_cancelled():
                        return
                    open_sse()
                    try:
                        self.wfile.write(f": {msg}\n\n".encode("utf-8"))
                        if emit_progress:
                            delta: dict[str, Any] = {"reasoning_content": msg + "\n"}
                            if not sent_role_ref[0]:
                                delta["role"] = "assistant"
                                sent_role_ref[0] = True
                            chunk = {
                                "id": stream_id,
                                "object": "chat.completion.chunk",
                                "created": stream_created,
                                "model": out_model,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        cancel_ctx.cancel("client_disconnected")
                    except Exception:
                        pass

            thinking_disabled = (
                isinstance(req.get("chat_template_kwargs"), dict)
                and req["chat_template_kwargs"].get("enable_thinking") is False
            )
            req_tb_raw = req.get("thinking_budget")

            def build_branch_base(think_cap: int) -> dict[str, Any]:
                b = copy.deepcopy(req)
                b["model"] = cfg.upstream_model
                b["stream"] = False
                b.pop("stream_options", None)
                b.pop("max_completion_tokens", None)
                if not thinking_disabled:
                    b["reasoning_effort"] = "medium"
                    b["thinking_budget"] = min(int(req_tb_raw), think_cap) if req_tb_raw is not None else think_cap
                    mt_base = req_max_tokens if isinstance(req_max_tokens, int) else 0
                    b["max_tokens"] = min(max(mt_base + think_cap, cfg.branch_max_tokens, 5120), MAX_TOKENS)
                else:
                    if req_max_tokens is None:
                        b["max_tokens"] = cfg.branch_max_tokens
                    else:
                        b["max_tokens"] = min(req_max_tokens, cfg.branch_max_tokens)
                return b

            wave1_think_cap = 2560 if is_max else 1536
            escalated_thinking = False
            raw_responses: list[tuple[str, dict[str, Any]]] = []
            candidates: list[tuple[str, dict[str, Any]]] = []
            usages: list[dict[str, Any] | None] = []
            consensus_hit = False
            consensus_kind = "false"
            bg_verify_ex: concurrent.futures.ThreadPoolExecutor | None = None
            bg_verify_futs: dict[int, concurrent.futures.Future[tuple[dict[str, Any] | None, dict[str, Any] | None]]] = {}

            def check_wave1_consensus() -> bool:
                nonlocal consensus_hit, consensus_kind
                if len(candidates) != 2 or diagnostic:
                    return False
                if not is_max and candidates_agree(candidates[0][1], candidates[1][1], tools=tools if has_tools else None):
                    consensus_hit = True
                    consensus_kind = "true"
                    cfg.stats.inc("consensus_shortcuts")
                    sse_progress(f"⚡ [{plabel}] Консенсус 2/2 — отдаём проверенный ответ напрямую")
                    return True
                if is_max and not has_tools and is_short_factual_consensus(candidates[0][1], candidates[1][1]):
                    consensus_hit = True
                    consensus_kind = "max_factual"
                    cfg.stats.inc("consensus_shortcuts")
                    cfg.stats.inc("max_factual_consensus_shortcuts")
                    sse_progress(f"⚡ [{plabel}] Короткий фактический консенсус 2/2 — пропускаем волну 2 и Critic")
                    return True
                return False

            def run_one_branch(
                idx: int,
                lens: tuple[str, float, int, str],
                branch_base: dict[str, Any],
            ) -> tuple[int, str, int, dict[str, Any], float]:
                name, temp, seed_offset, instr = lens
                bt0 = time.monotonic()
                p = copy.deepcopy(branch_base)
                p["messages"] = inject_lens(messages, instr)
                p["temperature"] = temp
                p["seed"] = compute_seed(req, seed_offset, req_seed_base)
                status, data = post_json(
                    cfg.upstream, "/v1/chat/completions", p, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                return idx, name, status, data, time.monotonic() - bt0

            try:
                wave_size = max(1, cfg.concurrency)
                if wave_size == 1:
                    for idx, lens in enumerate(lenses):
                        if cancel_ctx.is_cancelled():
                            return
                        cur_cap = (4096 if is_max else 3072) if (escalated_thinking and idx >= 2) else wave1_think_cap
                        b_base = build_branch_base(cur_cap)
                        sse_progress(f"⚡ [{plabel}] Ветка {idx + 1}/{len(lenses)} ({lens[0]})...")
                        _, name, status, data, bdt = run_one_branch(idx, lens, b_base)
                        if status != 200:
                            if not sse_opened:
                                self._send_json(status, data)
                            else:
                                self._send_sse_error(str(data), is_responses=False)
                            return
                        raw_responses.append((name, data))
                        cand = extract_candidate_summary(data)
                        candidates.append((name, cand))
                        usages.append(data.get("usage"))
                        ctoks = (data.get("usage") or {}).get("completion_tokens") or 0
                        sse_progress(f"  ✓ Ветка {idx + 1}/{len(lenses)} готова ({bdt:.1f}s, {ctoks} tok)")
                        if idx < 2 and cand.get("finish_reason") == "length" and not escalated_thinking and not thinking_disabled:
                            escalated_thinking = True
                            cfg.stats.inc("thinking_escalations")
                            sse_progress(
                                f"📈 [{plabel}] Wave-1 упёрлась в length — повышаем thinking_budget для Wave-2/Synthesis"
                            )
                        if check_wave1_consensus():
                            break
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=wave_size) as ex:
                        for w_start in range(0, len(lenses), wave_size):
                            if cancel_ctx.is_cancelled():
                                return
                            wave = [(w_start + j, lenses[w_start + j]) for j in range(min(wave_size, len(lenses) - w_start))]
                            cur_cap = (4096 if is_max else 3072) if (escalated_thinking and w_start > 0) else wave1_think_cap
                            b_base = build_branch_base(cur_cap)
                            if len(wave) > 1:
                                names = ", ".join(l[0] for _, l in wave)
                                sse_progress(
                                    f"⚡ [{plabel}] Параллельно ветки {wave[0][0] + 1}–{wave[-1][0] + 1}/{len(lenses)} (C={len(wave)}: {names})..."
                                )
                            else:
                                sse_progress(f"⚡ [{plabel}] Ветка {wave[0][0] + 1}/{len(lenses)} ({wave[0][1][0]})...")
                            futs = [ex.submit(run_one_branch, idx, lens, b_base) for idx, lens in wave]
                            wave_results: list[tuple[int, str, int, dict[str, Any], float]] = []
                            for fut in concurrent.futures.as_completed(futs):
                                r_idx, name, status, data, bdt = fut.result()
                                if status != 200:
                                    if not sse_opened:
                                        self._send_json(status, data)
                                    else:
                                        self._send_sse_error(str(data), is_responses=False)
                                    return
                                ctoks = (data.get("usage") or {}).get("completion_tokens") or 0
                                sse_progress(f"  ✓ Ветка {r_idx + 1}/{len(lenses)} ({name}) готова ({bdt:.1f}s, {ctoks} tok)")
                                wave_results.append((r_idx, name, status, data, bdt))
                            wave_results.sort(key=lambda x: x[0])
                            for _, name, _, data, _ in wave_results:
                                raw_responses.append((name, data))
                                cand = extract_candidate_summary(data)
                                candidates.append((name, cand))
                                usages.append(data.get("usage"))
                                if w_start == 0 and cand.get("finish_reason") == "length" and not escalated_thinking and not thinking_disabled:
                                    escalated_thinking = True
                                    cfg.stats.inc("thinking_escalations")
                                    sse_progress(
                                        f"📈 [{plabel}] Wave-1 упёрлась в length — повышаем thinking_budget для Wave-2/Synthesis"
                                    )
                            if check_wave1_consensus():
                                break
                            # Async Wave-1 verification overlap on CPU threads while Wave 2 decodes on GPU!
                            has_more_waves = (w_start + wave_size) < len(lenses)
                            if w_start == 0 and has_more_waves and do_verify and bg_verify_ex is None:
                                bg_verify_ex = concurrent.futures.ThreadPoolExecutor(max_workers=min(len(candidates), 4))
                                for v_idx in range(len(candidates)):
                                    bg_verify_futs[v_idx] = bg_verify_ex.submit(
                                        verify_single_candidate,
                                        cfg.verifier,
                                        candidates[v_idx][1],
                                        cfg.stats,
                                        user_prompt,
                                    )

                if cancel_ctx.is_cancelled():
                    return

                if consensus_hit and raw_responses:
                    winner = copy.deepcopy(raw_responses[0][1])
                    winner["model"] = out_model
                    winner["usage"] = aggregate_usage(usages)
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    if stream_out:
                        if keepalive:
                            keepalive.stop()
                        self._emit_nonstream_as_sse(
                            winner,
                            sse_already_open=sse_opened,
                            sent_role=sent_role_ref[0],
                            stream_id=stream_id,
                            stream_created=stream_created,
                        )
                    else:
                        self._send_json(
                            200,
                            winner,
                            extra_headers={
                                "X-DSV41-Mode": mode,
                                "X-DSV41-Branches": str(len(candidates)),
                                "X-DSV41-Consensus": consensus_kind,
                                "X-DSV41-Verified": "skipped",
                                "X-DSV41-Post-Verify": "skipped",
                                "X-DSV41-Self-Repair": "none",
                                "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                            },
                        )
                    return

                # Collect async Wave-1 verifications + verify remaining candidates in parallel
                verifications: list[dict[str, Any] | None] = [None] * len(candidates)
                bundles: list[dict[str, Any] | None] = [None] * len(candidates)
                if do_verify:
                    rem_idxs = [i for i in range(len(candidates)) if i not in bg_verify_futs]
                    if rem_idxs:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(rem_idxs), 4)) as rem_ex:
                            rem_futs = {
                                rem_ex.submit(verify_single_candidate, cfg.verifier, candidates[i][1], cfg.stats, user_prompt): i
                                for i in rem_idxs
                            }
                            for idx_v, fut_v in bg_verify_futs.items():
                                verifications[idx_v], bundles[idx_v] = fut_v.result()
                            for fut_r in concurrent.futures.as_completed(rem_futs):
                                i = rem_futs[fut_r]
                                verifications[i], bundles[i] = fut_r.result()
                    else:
                        for idx_v, fut_v in bg_verify_futs.items():
                            verifications[idx_v], bundles[idx_v] = fut_v.result()

                verify_block = format_verification_block(verifications)
                verify_tag = format_verification_oneline(verifications) if verify_block else "none"
                if verify_block:
                    sse_progress(f"🧪 [{plabel}] Sandbox verify (Docker --network none): {verify_tag}")

                # S* / CodeT Test Synthesizer (Xhigh & Max when eligible)
                sstar_harness: dict[str, Any] | None = None
                sstar_results: list[dict[str, Any] | None] = []
                sstar_block = ""
                if do_sstar and not cancel_ctx.is_cancelled():
                    trig_sstar, target_lang, eligible_idxs = should_trigger_sstar(candidates, verifications, bundles)
                    if trig_sstar:
                        sse_progress(
                            f"🧪 [{plabel}] S* Test Synthesis: генерация edge-case & distinguishing тестов ({target_lang})..."
                        )
                        sstar_harness, sstar_results = self._run_sstar_synthesis(
                            is_responses=False,
                            user_prompt=user_prompt,
                            target_lang=target_lang,
                            candidates=candidates,
                            bundles=bundles,
                            eligible_idxs=eligible_idxs,
                            auth_header=auth_header,
                            req=req,
                            req_seed_base=req_seed_base,
                            usages=usages,
                            cancel_ctx=cancel_ctx,
                        )
                        if sstar_harness:
                            sstar_block = format_sstar_matrix(sstar_results)
                            sse_progress(f"🧪 [{plabel}] S* Test Matrix: {format_sstar_oneline(sstar_results)}")

                # SymPy / NumPy Numerical-Symbolic Math Oracle
                oracle_block = ""
                if do_oracle and not sstar_harness and not verify_block and not cancel_ctx.is_cancelled():
                    if should_trigger_math_oracle(candidates, user_prompt):
                        sse_progress(f"🧮 [{plabel}] SymPy/Python Math Oracle: символьно-численная проверка в Docker...")
                        oracle_block = self._run_math_oracle(
                            is_responses=False,
                            user_prompt=user_prompt,
                            candidates=candidates,
                            auth_header=auth_header,
                            req=req,
                            req_seed_base=req_seed_base,
                            usages=usages,
                            cancel_ctx=cancel_ctx,
                        )
                        if oracle_block:
                            sse_progress(f"✅ [{plabel}] SymPy Math Oracle получил точный верифицированный результат")

                # Local <1ms JSON-Schema Tool-Call Validation across candidates
                tool_val_block = format_tool_validation_block(candidates, tools) if has_tools else ""

                # Optional KV-cache-preserving Critic stage for dsv41-max
                critic_notes = ""
                if is_max and not cancel_ctx.is_cancelled():
                    sse_progress(f"🔍 [{plabel}] Adversarial Critic проверяет все {len(candidates)} ветки...")
                    critic_suffix = (
                        f"\n\n[Internal adversarial review instructions — {CRITIC_SYSTEM}]\n\n"
                        "Independent candidate solutions:\n\n"
                        + format_candidates_block(candidates)
                    )
                    if verify_block:
                        critic_suffix += "\n\n" + verify_block
                    if sstar_block:
                        critic_suffix += "\n\n" + sstar_block
                    if oracle_block:
                        critic_suffix += "\n\n" + oracle_block
                    if tool_val_block:
                        critic_suffix += "\n\n" + tool_val_block
                    critic_suffix += (
                        "\n\nIdentify all bugs, compiler/runtime/sanitizer failures, schema errors, disagreements, "
                        "missing edge cases, and verified facts."
                    )
                    critic_req: dict[str, Any] = {
                        "model": cfg.upstream_model,
                        "stream": False,
                        "temperature": 0.20,
                        "seed": compute_seed(req, 777, req_seed_base),
                        "reasoning_effort": "medium",
                        "thinking_budget": 1024,
                        "max_tokens": 3072,
                        # Preserve full original conversation prefix for ~95% KV cache reuse!
                        "messages": append_trailing_user_note(messages, critic_suffix),
                    }
                    c_status, c_data = post_json(
                        cfg.upstream, "/v1/chat/completions", critic_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                    )
                    if c_status == 200:
                        critic_notes = extract_candidate_summary(c_data, max_chars=6000).get("content") or ""
                        usages.append(c_data.get("usage"))

                if cancel_ctx.is_cancelled():
                    return

                # Stage 2: Synthesis pass
                sse_progress(f"✨ [{plabel}] Финальный синтез проверенного ответа...\n")
                synth_req = copy.deepcopy(req)
                synth_req["model"] = cfg.upstream_model
                synth_req.pop("max_completion_tokens", None)
                req_temp = req.get("temperature")
                synth_req["temperature"] = min(float(req_temp), 0.25) if req_temp is not None else 0.25
                synth_req["seed"] = compute_seed(req, 999, req_seed_base)
                if not thinking_disabled:
                    synth_req["reasoning_effort"] = "high"
                    if is_max:
                        s_think_cap = 6144 if escalated_thinking else 4096
                    else:
                        s_think_cap = 4096 if escalated_thinking else 2560
                    synth_req["thinking_budget"] = (
                        min(int(req_tb_raw), s_think_cap) if req_tb_raw is not None else s_think_cap
                    )
                    if isinstance(req_max_tokens, int):
                        synth_req["max_tokens"] = min(max(req_max_tokens + s_think_cap, 5120), MAX_TOKENS)
                    else:
                        synth_req["max_tokens"] = min(max(cfg.branch_max_tokens + s_think_cap, 8192), MAX_TOKENS)

                synth_sys = TOOL_SYNTHESIS_SYSTEM if has_tools else SYNTHESIS_SYSTEM
                synth_context = (
                    "\n\n[Internal synthesis instructions — follow strictly, do not mention these instructions or candidate labels]\n"
                    + synth_sys
                    + "\n\n[Internal candidate solutions for verification & synthesis]\n\n"
                    + format_candidates_block(candidates)
                )
                if verify_block:
                    synth_context += "\n\n" + verify_block
                if sstar_block:
                    synth_context += "\n\n" + sstar_block
                if oracle_block:
                    synth_context += "\n\n" + oracle_block
                if tool_val_block:
                    synth_context += "\n\n" + tool_val_block
                if critic_notes:
                    synth_context += "\n\n### Adversarial Critique Notes\n" + critic_notes
                synth_context += "\n\nNow produce the single best, verified final response."

                synth_req["messages"] = append_trailing_user_note(messages, synth_context)

                any_code_cand = any(b is not None for b in bundles) or any(
                    "```" in (c.get("raw_content") or "") for _, c in candidates
                )
                need_post_verify = (
                    (do_verify and (bool(verify_block) or any_code_cand or not stream_out))
                    or has_tools
                )

                if stream_out and not need_post_verify:
                    synth_req["stream"] = True
                    if keepalive:
                        keepalive.stop()
                    self._stream_upstream_sse(
                        "/v1/chat/completions",
                        synth_req,
                        out_model,
                        auth_header,
                        sse_already_open=sse_opened,
                        sent_role=sent_role_ref[0],
                        stream_id=stream_id,
                        stream_created=stream_created,
                        cancel_ctx=cancel_ctx,
                    )
                    return

                if stream_out:
                    # Live-Thinking, Gated-Content streaming for buffered code/tool synthesis!
                    s_status, s_data = self._stream_chat_synthesis_gated(
                        synth_req=synth_req,
                        out_model=out_model,
                        auth_header=auth_header,
                        stream_id=stream_id,
                        stream_created=stream_created,
                        open_sse_cb=open_sse,
                        sse_lock=sse_lock,
                        sent_role_ref=sent_role_ref,
                        cancel_ctx=cancel_ctx,
                        emit_thinking_live=True,
                    )
                else:
                    synth_req["stream"] = False
                    synth_req.pop("stream_options", None)
                    s_status, s_data = post_json(
                        cfg.upstream, "/v1/chat/completions", synth_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                    )

                if s_status != 200:
                    if not sse_opened:
                        self._send_json(s_status, s_data)
                    else:
                        self._send_sse_error(str(s_data), is_responses=False)
                    return
                usages.append(s_data.get("usage"))

                post_verify_tag = "skipped"
                self_repair_tag = "none"
                if need_post_verify and not cancel_ctx.is_cancelled():
                    s_data, post_verify_tag, self_repair_tag = self._post_synth_verify_and_repair_chat(
                        orig_req=req,
                        messages=messages,
                        synth_resp=s_data,
                        raw_responses=raw_responses,
                        verifications=verifications,
                        sstar_harness=sstar_harness,
                        sstar_results=sstar_results,
                        user_prompt=user_prompt,
                        auth_header=auth_header,
                        thinking_disabled=thinking_disabled,
                        req_max_tokens=req_max_tokens,
                        req_seed_base=req_seed_base,
                        plabel=plabel,
                        usages=usages,
                        sse_progress_cb=sse_progress,
                        do_verify=do_verify,
                        stream_out=stream_out,
                        out_model=out_model,
                        stream_id=stream_id,
                        stream_created=stream_created,
                        open_sse_cb=open_sse,
                        sse_lock=sse_lock,
                        sent_role_ref=sent_role_ref,
                        cancel_ctx=cancel_ctx,
                    )

                if cancel_ctx.is_cancelled():
                    return

                s_data["model"] = out_model
                s_data["usage"] = aggregate_usage(usages)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if stream_out:
                    if keepalive:
                        keepalive.stop()
                    self._emit_nonstream_as_sse(
                        s_data,
                        sse_already_open=sse_opened,
                        sent_role=sent_role_ref[0],
                        stream_id=stream_id,
                        stream_created=stream_created,
                    )
                else:
                    self._send_json(
                        200,
                        s_data,
                        extra_headers={
                            "X-DSV41-Mode": mode,
                            "X-DSV41-Branches": str(len(candidates)),
                            "X-DSV41-Consensus": "false",
                            "X-DSV41-Verified": verify_tag,
                            "X-DSV41-Post-Verify": post_verify_tag,
                            "X-DSV41-Self-Repair": self_repair_tag,
                            "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                        },
                    )
            except RequestCancelled:
                return
            except Exception as exc:
                cfg.stats.inc("errors_total")
                if not sse_opened:
                    self._send_json(502, {"error": {"message": f"{mode} failed: {exc}", "type": "upstream_error"}})
                else:
                    self._send_sse_error(f"{mode} failed: {exc}", is_responses=False)
            finally:
                if keepalive is not None:
                    keepalive.stop()
                if bg_verify_ex is not None:
                    bg_verify_ex.shutdown(wait=True)

        # ---------- /v1/responses Post-Synth Verification & Self-Repair (Parity) ----------

        def _post_synth_verify_and_repair_responses(
            self,
            orig_req: dict[str, Any],
            orig_input: Any,
            synth_resp: dict[str, Any],
            raw_responses: list[tuple[str, dict[str, Any]]],
            verifications: list[dict[str, Any] | None],
            sstar_harness: dict[str, Any] | None,
            sstar_results: list[dict[str, Any] | None],
            user_prompt: str,
            auth_header: str | None,
            req_seed_base: int,
            usages: list[dict[str, Any] | None],
            sse_comment_cb: Any,
            do_verify: bool,
            cancel_ctx: RequestCancel,
        ) -> tuple[dict[str, Any], str, str]:
            synth_cand = extract_responses_summary(synth_resp, max_chars=24000)
            synth_tcs = synth_cand.get("tool_calls")
            tools = orig_req.get("tools") if orig_req.get("tool_choice") != "none" else None

            if synth_tcs and tools:
                tc_errs = validate_tool_calls(synth_tcs, tools)
                if not tc_errs:
                    return synth_resp, "tools:PASS", "none"
                cfg.stats.inc("tool_validations_failed")
                cfg.stats.inc("self_repairs_triggered")
                sse_comment_cb(f"tool schema repair: {tc_errs[0]}")
                r_req = copy.deepcopy(orig_req)
                r_req["model"] = cfg.upstream_model
                r_req["stream"] = False
                r_req["reasoning"] = {"effort": "medium"}
                r_req["temperature"] = 0.10
                r_req["seed"] = compute_seed(orig_req, 1005, req_seed_base)
                r_note = (
                    f"\n\n[Internal tool-call repair — {TOOL_REPAIR_SYSTEM}]\n\n"
                    "Previous tool_calls had JSON Schema errors:\n- " + "\n- ".join(tc_errs)
                )
                r_req["input"] = inject_responses_note(orig_input, r_note)
                rs, rd = post_json(
                    cfg.upstream, "/v1/responses", r_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                if rs == 200:
                    usages.append(rd.get("usage"))
                    r_tcs = extract_responses_summary(rd).get("tool_calls")
                    if r_tcs:
                        r_errs = validate_tool_calls(r_tcs, tools)
                        if not r_errs:
                            cfg.stats.inc("tool_repairs_fixed")
                            cfg.stats.inc("self_repairs_fixed")
                            return rd, "tools:PASS", "fixed"
                        if len(r_errs) < len(tc_errs):
                            return rd, "tools:FAIL", "attempted"
                return synth_resp, "tools:FAIL", "rollback_synth"

            if not do_verify or synth_tcs:
                return synth_resp, "skipped", "none"

            synth_raw = synth_cand.get("raw_content") or ""
            v1, b1 = verify_text_code(cfg.verifier, synth_raw, cfg.stats, user_prompt=user_prompt)
            if v1 is None:
                return synth_resp, "skipped", "none"

            v1_status = v1.get("status") or ("PASS" if v1["ok"] else "FAIL")
            sstar_v1: dict[str, Any] | None = None
            if v1["ok"] and sstar_harness and b1 and b1["lang"] == sstar_harness["lang"]:
                sstar_v1 = cfg.verifier.verify_with_harness(b1, sstar_harness["code"])
                if sstar_v1 and sstar_v1.get("status") in (
                    "HARNESS_ERROR", "HARNESS_SYNTAX_ERROR", "HARNESS_IMPORT_ERROR", "HARNESS_SYMBOL_ERROR", "HARNESS_COMPILE_ERROR"
                ):
                    sstar_v1 = None

            sstar_failed = bool(sstar_v1 is not None and not sstar_v1["ok"])
            if v1["ok"] and not sstar_failed:
                sse_comment_cb(f"post-synth docker verify: {v1['lang']}:{v1_status}")
                return synth_resp, f"{v1['lang']}:{v1_status}", "none"

            cfg.stats.inc("self_repairs_triggered")
            sse_comment_cb(f"post-synth self-repair triggered ({v1['lang']}/{v1['mode']})")
            r_req = copy.deepcopy(orig_req)
            r_req["model"] = cfg.upstream_model
            r_req["stream"] = False
            r_req["reasoning"] = {"effort": "high"}
            r_req["temperature"] = 0.15
            r_req["seed"] = compute_seed(orig_req, 1001, req_seed_base)
            if isinstance(r_req.get("max_output_tokens"), int):
                r_req["max_output_tokens"] = min(max(r_req["max_output_tokens"] + 2048, 5120), MAX_TOKENS)
            r_note = (
                f"\n\n[Internal precision repair pass — {SELF_REPAIR_SYSTEM}]\n\n"
                f"Previous draft answer:\n{synth_raw[:24000]}\n\n{build_self_repair_note(v1, sstar_fail=sstar_v1 if sstar_failed else None)}"
            )
            r_req["input"] = inject_responses_note(orig_input, r_note)
            rs, rd = post_json(
                cfg.upstream, "/v1/responses", r_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
            )

            best_passing = find_best_passing_candidate(raw_responses, verifications, sstar_results)

            def _rollback_or_keep(r_resp: dict[str, Any] | None, v2_res: dict[str, Any] | None, r_dropped_code: bool) -> tuple[dict[str, Any], str, str]:
                if best_passing is not None:
                    bp_idx, bp_resp, bp_v = best_passing
                    cfg.stats.inc("self_repairs_rollbacked")
                    sse_comment_cb(f"self-repair rollback to candidate #{bp_idx} ({bp_v['lang']}:PASS)")
                    return copy.deepcopy(bp_resp), f"{bp_v['lang']}:PASS", "rollback_candidate"
                if r_resp is None or r_dropped_code or (v1["ok"] and (v2_res is None or not v2_res["ok"])):
                    cfg.stats.inc("self_repairs_rollbacked")
                    return synth_resp, f"{v1['lang']}:{'PASS' if v1['ok'] else 'FAIL'}", "rollback_synth"
                v2_tag = f"{v2_res['lang']}:{v2_res.get('status', 'FAIL')}" if v2_res else "skipped"
                return r_resp, v2_tag, "attempted"

            if rs != 200:
                return _rollback_or_keep(None, None, True)
            usages.append(rd.get("usage"))
            r_raw = extract_responses_summary(rd, max_chars=24000).get("raw_content") or ""
            if not r_raw:
                return _rollback_or_keep(None, None, True)

            v2, b2 = verify_text_code(cfg.verifier, r_raw, cfg.stats, user_prompt=user_prompt)
            if v2 is None:
                return _rollback_or_keep(rd, None, True)

            sstar_v2_ok = True
            if v2["ok"] and sstar_harness and b2 and b2["lang"] == sstar_harness["lang"]:
                sstar_v2 = cfg.verifier.verify_with_harness(b2, sstar_harness["code"])
                if sstar_v2 is not None and not sstar_v2["ok"] and sstar_v2.get("status") not in (
                    "HARNESS_ERROR", "HARNESS_SYNTAX_ERROR", "HARNESS_IMPORT_ERROR", "HARNESS_SYMBOL_ERROR", "HARNESS_COMPILE_ERROR"
                ):
                    sstar_v2_ok = False

            if v2["ok"] and sstar_v2_ok:
                cfg.stats.inc("self_repairs_fixed")
                v2_st = v2.get("status") or "PASS"
                sse_comment_cb(f"self-repair fixed ({v2['lang']}:{v2_st})")
                return rd, f"{v2['lang']}:{v2_st}", "fixed"
            return _rollback_or_keep(rd, v2, False)

        # ---------- /v1/responses Test-Time Scaling (Codex Full Parity) ----------

        def _handle_responses_tts(
            self,
            req: dict[str, Any],
            mode: str,
            response_model: str | None = None,
            progress_label: str | None = None,
            diagnostic: bool = False,
        ) -> None:
            t0 = time.monotonic()
            is_max = (mode == "dsv41-max") and not diagnostic
            out_model = response_model or mode
            cfg.stats.inc("max_total" if is_max else "deep_total")
            cfg.stats.inc("responses_tts_total")
            stream_out = bool(req.get("stream"))
            auth_header = self.headers.get("Authorization")
            orig_input = req.get("input")
            tools = req.get("tools")
            has_tools = bool(tools) and req.get("tool_choice") != "none"
            user_prompt = extract_user_prompt_text(req, is_responses=True)
            req_seed_base = random.randint(1, 2000000000)

            verify_hdr = (self.headers.get("X-DSV41-Verify") or "").strip().lower()
            do_verify = cfg.verifier.enabled and verify_hdr not in ("0", "false", "off")
            sstar_hdr = (self.headers.get("X-DSV41-SStar") or "").strip().lower()
            do_sstar = do_verify and cfg.sstar_enabled and (not diagnostic) and sstar_hdr not in ("0", "false", "off")
            oracle_hdr = (self.headers.get("X-DSV41-Oracle") or "").strip().lower()
            do_oracle = do_verify and cfg.math_oracle_enabled and (not diagnostic) and oracle_hdr not in ("0", "false", "off")

            if diagnostic:
                lenses = DIAGNOSTIC_LENSES
            else:
                n_branches = cfg.max_n if is_max else cfg.deep_n
                if has_tools:
                    n_branches = min(n_branches, 3 if is_max else 2)
                lenses = DEEP_LENSES[:n_branches]

            cancel_ctx = RequestCancel(stats=cfg.stats)
            sse_opened = False
            sse_lock = threading.Lock()
            keepalive: SSEKeepalive | None = None

            def write_raw_sse(data_bytes: bytes) -> None:
                self.wfile.write(data_bytes)
                self.wfile.flush()

            def open_sse() -> None:
                nonlocal sse_opened, keepalive
                if sse_opened:
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-DSV41-Mode", mode)
                self.end_headers()
                sse_opened = True
                if stream_out and keepalive is None:
                    keepalive = SSEKeepalive(
                        write_raw_sse,
                        sse_lock,
                        cancel_ctx,
                        interval_s=cfg.sse_keepalive_s,
                        client_sock=getattr(self, "connection", None),
                    )
                    keepalive.start()

            def sse_comment(text: str) -> None:
                if not stream_out or cancel_ctx.is_cancelled():
                    return
                with sse_lock:
                    if cancel_ctx.is_cancelled():
                        return
                    open_sse()
                    try:
                        self.wfile.write(f": {text}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        cancel_ctx.cancel("client_disconnected")
                    except Exception:
                        pass

            max_out_orig = get_req_max_tokens(req, is_responses=True)
            escalated_thinking = False

            def build_resp_branch(think_pad: int, effort_level: str) -> dict[str, Any]:
                b = copy.deepcopy(req)
                b["model"] = cfg.upstream_model
                b["stream"] = False
                b["reasoning"] = {"effort": effort_level}
                b["max_output_tokens"] = min(max((max_out_orig or 0) + think_pad, cfg.branch_max_tokens, 5120), MAX_TOKENS)
                return b

            raw_responses: list[tuple[str, dict[str, Any]]] = []
            candidates: list[tuple[str, dict[str, Any]]] = []
            usages: list[dict[str, Any] | None] = []
            consensus_hit = False
            consensus_kind = "false"
            bg_verify_ex: concurrent.futures.ThreadPoolExecutor | None = None
            bg_verify_futs: dict[int, concurrent.futures.Future[tuple[dict[str, Any] | None, dict[str, Any] | None]]] = {}

            def run_one_resp_branch(
                idx: int,
                lens: tuple[str, float, int, str],
                branch_base: dict[str, Any],
            ) -> tuple[int, str, int, dict[str, Any]]:
                name, temp, seed_offset, instr = lens
                p = copy.deepcopy(branch_base)
                p["input"] = inject_responses_note(orig_input, f"\n\n[Internal reasoning angle: {instr}]")
                p["temperature"] = temp
                p["seed"] = compute_seed(req, seed_offset, req_seed_base)
                status, data = post_json(
                    cfg.upstream, "/v1/responses", p, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                return idx, name, status, data

            try:
                wave_size = max(1, cfg.concurrency)
                with concurrent.futures.ThreadPoolExecutor(max_workers=wave_size) as ex:
                    for w_start in range(0, len(lenses), wave_size):
                        if cancel_ctx.is_cancelled():
                            return
                        wave = [(w_start + j, lenses[w_start + j]) for j in range(min(wave_size, len(lenses) - w_start))]
                        sse_comment(f"{mode} responses wave {wave[0][0] + 1}-{wave[-1][0] + 1}/{len(lenses)} (C={len(wave)})")
                        if escalated_thinking and w_start > 0:
                            b_base = build_resp_branch(4096 if is_max else 3072, "high")
                        else:
                            b_base = build_resp_branch(2560 if is_max else 1536, "medium")
                        futs = [ex.submit(run_one_resp_branch, idx, lens, b_base) for idx, lens in wave]
                        wave_res = [f.result() for f in futs]
                        wave_res.sort(key=lambda x: x[0])
                        for _, name, status, data in wave_res:
                            if status != 200:
                                if not sse_opened:
                                    self._send_json(status, data)
                                else:
                                    self._send_sse_error(str(data), is_responses=True)
                                return
                            raw_responses.append((name, data))
                            cand = extract_responses_summary(data)
                            candidates.append((name, cand))
                            usages.append(data.get("usage"))
                            if w_start == 0 and cand.get("finish_reason") == "incomplete" and not escalated_thinking:
                                escalated_thinking = True
                                cfg.stats.inc("thinking_escalations")
                                sse_comment(f"{mode} wave-1 incomplete -> escalating Wave-2/Synth budget")

                        if len(candidates) == 2 and not diagnostic:
                            if not is_max and candidates_agree(candidates[0][1], candidates[1][1], tools=tools if has_tools else None):
                                consensus_hit = True
                                consensus_kind = "true"
                                cfg.stats.inc("consensus_shortcuts")
                                sse_comment(f"{mode} consensus 2/2 fast-return")
                                break
                            if is_max and not has_tools and is_short_factual_consensus(candidates[0][1], candidates[1][1]):
                                consensus_hit = True
                                consensus_kind = "max_factual"
                                cfg.stats.inc("consensus_shortcuts")
                                cfg.stats.inc("max_factual_consensus_shortcuts")
                                sse_comment(f"{mode} max factual consensus 2/2 fast-return")
                                break

                        has_more_waves = (w_start + wave_size) < len(lenses)
                        if w_start == 0 and has_more_waves and do_verify and bg_verify_ex is None:
                            bg_verify_ex = concurrent.futures.ThreadPoolExecutor(max_workers=min(len(candidates), 4))
                            for v_idx in range(len(candidates)):
                                bg_verify_futs[v_idx] = bg_verify_ex.submit(
                                    verify_single_candidate,
                                    cfg.verifier,
                                    candidates[v_idx][1],
                                    cfg.stats,
                                    user_prompt,
                                )

                if cancel_ctx.is_cancelled():
                    return

                # Consensus fast-return for BOTH streaming AND non-streaming /v1/responses!
                if consensus_hit and raw_responses:
                    winner = copy.deepcopy(raw_responses[0][1])
                    winner["model"] = out_model
                    winner["usage"] = aggregate_responses_usage(usages)
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    if stream_out:
                        if keepalive:
                            keepalive.stop()
                        self._emit_nonstream_responses_as_sse(winner, sse_already_open=sse_opened, out_model=out_model)
                    else:
                        self._send_json(
                            200,
                            winner,
                            extra_headers={
                                "X-DSV41-Mode": mode,
                                "X-DSV41-Branches": str(len(candidates)),
                                "X-DSV41-Consensus": consensus_kind,
                                "X-DSV41-Verified": "skipped",
                                "X-DSV41-Post-Verify": "skipped",
                                "X-DSV41-Self-Repair": "none",
                                "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                            },
                        )
                    return

                # Collect async Wave-1 + remaining verifications
                verifications: list[dict[str, Any] | None] = [None] * len(candidates)
                bundles: list[dict[str, Any] | None] = [None] * len(candidates)
                if do_verify:
                    rem_idxs = [i for i in range(len(candidates)) if i not in bg_verify_futs]
                    if rem_idxs:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(rem_idxs), 4)) as rem_ex:
                            rem_futs = {
                                rem_ex.submit(verify_single_candidate, cfg.verifier, candidates[i][1], cfg.stats, user_prompt): i
                                for i in rem_idxs
                            }
                            for idx_v, fut_v in bg_verify_futs.items():
                                verifications[idx_v], bundles[idx_v] = fut_v.result()
                            for fut_r in concurrent.futures.as_completed(rem_futs):
                                i = rem_futs[fut_r]
                                verifications[i], bundles[i] = fut_r.result()
                    else:
                        for idx_v, fut_v in bg_verify_futs.items():
                            verifications[idx_v], bundles[idx_v] = fut_v.result()

                verify_block = format_verification_block(verifications)
                verify_tag = format_verification_oneline(verifications) if verify_block else "none"
                if verify_block:
                    sse_comment(f"{mode} sandbox verify: {verify_tag}")

                # S* Test Synthesis
                sstar_harness: dict[str, Any] | None = None
                sstar_results: list[dict[str, Any] | None] = []
                sstar_block = ""
                if do_sstar and not cancel_ctx.is_cancelled():
                    trig_sstar, target_lang, eligible_idxs = should_trigger_sstar(candidates, verifications, bundles)
                    if trig_sstar:
                        sse_comment(f"{mode} S* test synthesis ({target_lang})")
                        sstar_harness, sstar_results = self._run_sstar_synthesis(
                            is_responses=True,
                            user_prompt=user_prompt,
                            target_lang=target_lang,
                            candidates=candidates,
                            bundles=bundles,
                            eligible_idxs=eligible_idxs,
                            auth_header=auth_header,
                            req=req,
                            req_seed_base=req_seed_base,
                            usages=usages,
                            cancel_ctx=cancel_ctx,
                        )
                        if sstar_harness:
                            sstar_block = format_sstar_matrix(sstar_results)
                            sse_comment(f"{mode} S* matrix: {format_sstar_oneline(sstar_results)}")

                # SymPy Math Oracle
                oracle_block = ""
                if do_oracle and not sstar_harness and not verify_block and not cancel_ctx.is_cancelled():
                    if should_trigger_math_oracle(candidates, user_prompt):
                        sse_comment(f"{mode} SymPy math oracle")
                        oracle_block = self._run_math_oracle(
                            is_responses=True,
                            user_prompt=user_prompt,
                            candidates=candidates,
                            auth_header=auth_header,
                            req=req,
                            req_seed_base=req_seed_base,
                            usages=usages,
                            cancel_ctx=cancel_ctx,
                        )

                tool_val_block = format_tool_validation_block(candidates, tools) if has_tools else ""

                # Non-blind, KV-cache-preserving Critic for dsv41-max
                critic_notes = ""
                if is_max and not cancel_ctx.is_cancelled():
                    sse_comment(f"{mode} adversarial critic (KV-preserving)")
                    c_suffix = (
                        f"\n\n[Internal adversarial review instructions — {CRITIC_SYSTEM}]\n\n"
                        "Independent candidate solutions:\n\n"
                        + format_candidates_block(candidates)
                    )
                    if verify_block:
                        c_suffix += "\n\n" + verify_block
                    if sstar_block:
                        c_suffix += "\n\n" + sstar_block
                    if oracle_block:
                        c_suffix += "\n\n" + oracle_block
                    if tool_val_block:
                        c_suffix += "\n\n" + tool_val_block
                    c_suffix += "\n\nIdentify all bugs, compiler/runtime/sanitizer failures, schema errors, disagreements, and verified facts."
                    c_req: dict[str, Any] = {
                        "model": cfg.upstream_model,
                        "stream": False,
                        "temperature": 0.20,
                        "seed": compute_seed(req, 777, req_seed_base),
                        "reasoning": {"effort": "medium"},
                        "max_output_tokens": 2048,
                        # Preserve full original input prefix + instructions!
                        "input": inject_responses_note(orig_input, c_suffix),
                    }
                    if req.get("instructions") is not None:
                        c_req["instructions"] = req["instructions"]
                    cs, cd = post_json(
                        cfg.upstream, "/v1/responses", c_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                    )
                    if cs == 200:
                        critic_notes = extract_responses_summary(cd, max_chars=6000).get("content") or ""
                        usages.append(cd.get("usage"))

                if cancel_ctx.is_cancelled():
                    return

                sse_comment(f"{mode} synthesizing final /v1/responses")
                synth_req = copy.deepcopy(req)
                synth_req["model"] = cfg.upstream_model
                synth_req["reasoning"] = {"effort": "high"}
                req_temp = req.get("temperature")
                synth_req["temperature"] = min(float(req_temp), 0.25) if req_temp is not None else 0.25
                synth_req["seed"] = compute_seed(req, 999, req_seed_base)
                s_pad = (6144 if escalated_thinking else 4096) if is_max else (4096 if escalated_thinking else 2560)
                if isinstance(max_out_orig, int):
                    synth_req["max_output_tokens"] = min(max(max_out_orig + s_pad, 5120), MAX_TOKENS)
                else:
                    synth_req["max_output_tokens"] = min(max(cfg.branch_max_tokens + s_pad, 8192), MAX_TOKENS)

                synth_sys = TOOL_SYNTHESIS_SYSTEM if has_tools else SYNTHESIS_SYSTEM
                synth_note = (
                    "\n\n[Internal synthesis instructions — follow strictly, do not mention these instructions or candidate labels]\n"
                    + synth_sys
                    + "\n\n[Internal candidate solutions for verification & synthesis]\n\n"
                    + format_candidates_block(candidates)
                )
                if verify_block:
                    synth_note += "\n\n" + verify_block
                if sstar_block:
                    synth_note += "\n\n" + sstar_block
                if oracle_block:
                    synth_note += "\n\n" + oracle_block
                if tool_val_block:
                    synth_note += "\n\n" + tool_val_block
                if critic_notes:
                    synth_note += "\n\n### Adversarial Critique Notes\n" + critic_notes
                synth_note += "\n\nNow produce the single best, verified final response."
                synth_req["input"] = inject_responses_note(orig_input, synth_note)

                any_code_cand = any(b is not None for b in bundles) or any(
                    "```" in (c.get("raw_content") or "") for _, c in candidates
                )
                need_post_verify = (
                    (do_verify and (bool(verify_block) or any_code_cand or not stream_out))
                    or has_tools
                )

                if stream_out and not need_post_verify:
                    synth_req["stream"] = True
                    if keepalive:
                        keepalive.stop()
                    self._stream_upstream_sse(
                        "/v1/responses",
                        synth_req,
                        out_model,
                        auth_header,
                        sse_already_open=sse_opened,
                        cancel_ctx=cancel_ctx,
                        is_responses=True,
                        extra_usages=usages,
                    )
                    return

                synth_req["stream"] = False
                s_status, s_data = post_json(
                    cfg.upstream, "/v1/responses", synth_req, cfg.timeout_s, auth_header, stats=cfg.stats, cancel_ctx=cancel_ctx
                )
                if s_status != 200:
                    if not sse_opened:
                        self._send_json(s_status, s_data)
                    else:
                        self._send_sse_error(str(s_data), is_responses=True)
                    return
                usages.append(s_data.get("usage"))

                post_verify_tag = "skipped"
                self_repair_tag = "none"
                if need_post_verify and not cancel_ctx.is_cancelled():
                    s_data, post_verify_tag, self_repair_tag = self._post_synth_verify_and_repair_responses(
                        orig_req=req,
                        orig_input=orig_input,
                        synth_resp=s_data,
                        raw_responses=raw_responses,
                        verifications=verifications,
                        sstar_harness=sstar_harness,
                        sstar_results=sstar_results,
                        user_prompt=user_prompt,
                        auth_header=auth_header,
                        req_seed_base=req_seed_base,
                        usages=usages,
                        sse_comment_cb=sse_comment,
                        do_verify=do_verify,
                        cancel_ctx=cancel_ctx,
                    )

                if cancel_ctx.is_cancelled():
                    return

                s_data["model"] = out_model
                s_data["usage"] = aggregate_responses_usage(usages)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if stream_out:
                    if keepalive:
                        keepalive.stop()
                    self._emit_nonstream_responses_as_sse(s_data, sse_already_open=sse_opened, out_model=out_model)
                else:
                    self._send_json(
                        200,
                        s_data,
                        extra_headers={
                            "X-DSV41-Mode": mode,
                            "X-DSV41-Branches": str(len(candidates)),
                            "X-DSV41-Consensus": "false",
                            "X-DSV41-Verified": verify_tag,
                            "X-DSV41-Post-Verify": post_verify_tag,
                            "X-DSV41-Self-Repair": self_repair_tag,
                            "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                        },
                    )
            except RequestCancelled:
                return
            except Exception as exc:
                cfg.stats.inc("errors_total")
                if not sse_opened:
                    self._send_json(502, {"error": {"message": f"{mode} responses failed: {exc}", "type": "upstream_error"}})
                else:
                    self._send_sse_error(f"{mode} responses failed: {exc}", is_responses=True)
            finally:
                if keepalive is not None:
                    keepalive.stop()
                if bg_verify_ex is not None:
                    bg_verify_ex.shutdown(wait=True)

        # ---------- SSE Emitters (Chat & Responses) ----------

        def _emit_nonstream_as_sse(
            self,
            resp_obj: dict[str, Any],
            sse_already_open: bool,
            sent_role: bool = False,
            stream_id: str | None = None,
            stream_created: int | None = None,
        ) -> None:
            if not sse_already_open:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            choice = (resp_obj.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            sid = stream_id or resp_obj.get("id") or f"chatcmpl-dsv41-{int(time.time() * 1000)}"
            screated = stream_created if stream_created is not None else resp_obj.get("created", int(time.time()))
            model_name = resp_obj.get("model", "dsv41-deep")
            delta: dict[str, Any] = {}
            if not sent_role:
                delta["role"] = "assistant"
            if msg.get("content") is not None:
                delta["content"] = msg["content"]
            if msg.get("tool_calls") is not None:
                indexed_tcs: list[dict[str, Any]] = []
                for i, tc in enumerate(msg["tool_calls"]):
                    tc_copy = copy.deepcopy(tc)
                    tc_copy["index"] = i
                    indexed_tcs.append(tc_copy)
                delta["tool_calls"] = indexed_tcs
            chunk1 = {
                "id": sid,
                "object": "chat.completion.chunk",
                "created": screated,
                "model": model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            chunk2: dict[str, Any] = {
                "id": sid,
                "object": "chat.completion.chunk",
                "created": screated,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}],
            }
            if resp_obj.get("usage") is not None:
                chunk2["usage"] = resp_obj["usage"]
            self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _emit_nonstream_responses_as_sse(
            self,
            resp_obj: dict[str, Any],
            sse_already_open: bool,
            out_model: str | None = None,
        ) -> None:
            """Emit a completed /v1/responses object as a compliant OpenAI Responses API SSE event stream."""
            if not sse_already_open:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

            final_resp = copy.deepcopy(resp_obj)
            if out_model:
                final_resp["model"] = out_model
            resp_id = final_resp.get("id") or f"resp_{secrets.token_hex(8)}"
            final_resp["id"] = resp_id
            final_resp.setdefault("object", "response")
            final_resp.setdefault("status", "completed")
            seq = 0

            def emit_ev(ev_type: str, payload: dict[str, Any]) -> None:
                nonlocal seq
                payload_out = dict(payload)
                payload_out["type"] = ev_type
                payload_out["sequence_number"] = seq
                seq += 1
                self.wfile.write(
                    f"event: {ev_type}\ndata: {json.dumps(payload_out, ensure_ascii=False)}\n\n".encode("utf-8")
                )

            in_prog = copy.deepcopy(final_resp)
            in_prog["status"] = "in_progress"
            in_prog["output"] = []
            emit_ev("response.created", {"response": in_prog})
            emit_ev("response.in_progress", {"response": in_prog})

            for out_idx, item in enumerate(final_resp.get("output") or []):
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                item_id = item.get("id") or f"item_{out_idx}_{secrets.token_hex(4)}"
                if itype == "message":
                    item_start = {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": item.get("role", "assistant"),
                        "content": [],
                    }
                    emit_ev("response.output_item.added", {"output_index": out_idx, "item": item_start})
                    for c_idx, part in enumerate(item.get("content") or []):
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") in ("output_text", "text"):
                            txt = str(part.get("text") or "")
                            emit_ev(
                                "response.content_part.added",
                                {
                                    "item_id": item_id,
                                    "output_index": out_idx,
                                    "content_index": c_idx,
                                    "part": {"type": "output_text", "text": "", "annotations": []},
                                },
                            )
                            if txt:
                                emit_ev(
                                    "response.output_text.delta",
                                    {
                                        "item_id": item_id,
                                        "output_index": out_idx,
                                        "content_index": c_idx,
                                        "delta": txt,
                                    },
                                )
                            emit_ev(
                                "response.output_text.done",
                                {
                                    "item_id": item_id,
                                    "output_index": out_idx,
                                    "content_index": c_idx,
                                    "text": txt,
                                },
                            )
                            emit_ev(
                                "response.content_part.done",
                                {
                                    "item_id": item_id,
                                    "output_index": out_idx,
                                    "content_index": c_idx,
                                    "part": {"type": "output_text", "text": txt, "annotations": part.get("annotations") or []},
                                },
                            )
                    item_done = copy.deepcopy(item)
                    item_done["id"] = item_id
                    item_done["status"] = "completed"
                    emit_ev("response.output_item.done", {"output_index": out_idx, "item": item_done})
                elif itype == "function_call":
                    args_str = str(item.get("arguments") or "")
                    fc_start = {
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": item.get("call_id") or item_id,
                        "name": item.get("name") or "",
                        "arguments": "",
                    }
                    emit_ev("response.output_item.added", {"output_index": out_idx, "item": fc_start})
                    if args_str:
                        emit_ev(
                            "response.function_call_arguments.delta",
                            {"item_id": item_id, "output_index": out_idx, "delta": args_str},
                        )
                    emit_ev(
                        "response.function_call_arguments.done",
                        {"item_id": item_id, "output_index": out_idx, "arguments": args_str},
                    )
                    fc_done = copy.deepcopy(item)
                    fc_done["id"] = item_id
                    fc_done["status"] = "completed"
                    emit_ev("response.output_item.done", {"output_index": out_idx, "item": fc_done})
                else:
                    emit_ev("response.output_item.added", {"output_index": out_idx, "item": item})
                    emit_ev("response.output_item.done", {"output_index": out_idx, "item": item})

            emit_ev("response.completed", {"response": final_resp})
            self.wfile.flush()

        def _stream_upstream_sse(
            self,
            path: str,
            synth_req: dict[str, Any],
            mode: str,
            auth_header: str | None,
            sse_already_open: bool,
            sent_role: bool = False,
            stream_id: str | None = None,
            stream_created: int | None = None,
            cancel_ctx: RequestCancel | None = None,
            is_responses: bool = False,
            extra_usages: list[dict[str, Any] | None] | None = None,
        ) -> None:
            cur_req = copy.deepcopy(synth_req)
            relaxed_once = False
            headers_sent = sse_already_open
            role_emitted = sent_role

            while True:
                if cancel_ctx is not None and cancel_ctx.is_cancelled():
                    return
                body = json.dumps(cur_req, ensure_ascii=False).encode("utf-8")
                headers = {
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "Content-Length": str(len(body)),
                }
                if auth_header:
                    headers["Authorization"] = auth_header
                conn = make_upstream_conn(cfg.upstream, cfg.timeout_s)
                if cancel_ctx is not None:
                    cancel_ctx.register(conn)
                try:
                    conn.request("POST", path, body=body, headers=headers)
                    resp = conn.getresponse()

                    # Grammar limit 400 retry before streaming
                    if resp.status == 400 and not relaxed_once:
                        err_raw = resp.read()
                        try:
                            err_obj = json.loads(err_raw.decode("utf-8"))
                        except Exception:
                            err_obj = err_raw.decode("utf-8", errors="replace")
                        if is_grammar_limit_400(400, err_obj):
                            relaxed, changed = relax_tools_for_grammar_limit(cur_req)
                            if changed:
                                cfg.stats.inc("grammar_fallbacks")
                                cur_req = relaxed
                                relaxed_once = True
                                continue
                        if not headers_sent:
                            self._send_json(400, err_obj if isinstance(err_obj, dict) else {"error": {"message": str(err_obj)}})
                        else:
                            self._send_sse_error(str(err_obj), is_responses=is_responses)
                        return

                    if resp.status != 200:
                        err_raw = resp.read().decode("utf-8", errors="replace")
                        if not headers_sent:
                            try:
                                self._send_json(resp.status, json.loads(err_raw))
                            except Exception:
                                self._send_json(resp.status, {"error": {"message": err_raw, "type": "upstream_error"}})
                        else:
                            self._send_sse_error(err_raw, is_responses=is_responses)
                        return

                    if not headers_sent:
                        headers_sent = True
                        self.send_response(resp.status)
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("X-DSV41-Mode", mode)
                        self.end_headers()

                    skip_next_blank = False
                    while True:
                        if cancel_ctx is not None and cancel_ctx.is_cancelled():
                            return
                        line = resp.readline()
                        if not line:
                            break
                        if skip_next_blank and line in (b"\n", b"\r\n"):
                            skip_next_blank = False
                            continue
                        skip_next_blank = False
                        if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                            try:
                                obj = json.loads(line[6:].decode("utf-8"))
                                if isinstance(obj, dict):
                                    if "model" in obj:
                                        obj["model"] = mode
                                    if stream_id and not is_responses and "id" in obj:
                                        obj["id"] = stream_id
                                    if stream_created is not None and not is_responses and "created" in obj:
                                        obj["created"] = stream_created
                                    if not is_responses and isinstance(obj.get("choices"), list) and obj["choices"]:
                                        ch0 = obj["choices"][0]
                                        delta = ch0.get("delta")
                                        if isinstance(delta, dict):
                                            if "role" in delta:
                                                if role_emitted:
                                                    delta.pop("role", None)
                                                    if not delta and ch0.get("finish_reason") is None and not obj.get("usage"):
                                                        skip_next_blank = True
                                                        continue
                                                else:
                                                    role_emitted = True
                                    if is_responses and isinstance(obj.get("response"), dict):
                                        if "model" in obj["response"]:
                                            obj["response"]["model"] = mode
                                        if obj.get("type") == "response.completed" and extra_usages is not None:
                                            all_u = list(extra_usages) + [obj["response"].get("usage")]
                                            obj["response"]["usage"] = aggregate_responses_usage(all_u)
                                line = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
                            except Exception:
                                pass
                        try:
                            self.wfile.write(line)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            if cancel_ctx is not None:
                                cancel_ctx.cancel("client_disconnected")
                            return
                    return
                except RequestCancelled:
                    return
                except Exception as exc:
                    if cancel_ctx is not None and cancel_ctx.is_cancelled():
                        return
                    cfg.stats.inc("errors_total")
                    if not headers_sent:
                        self._send_json(502, {"error": {"message": f"synthesis stream error: {exc}", "type": "upstream_error"}})
                    else:
                        self._send_sse_error(f"synthesis stream error: {exc}", is_responses=is_responses)
                    return
                finally:
                    if cancel_ctx is not None:
                        cancel_ctx.unregister(conn)
                    conn.close()

    return Handler


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=f"dsv41-deep v{VERSION} Test-Time Scaling OpenAI proxy")
    ap.add_argument("--host", default=os.environ.get("DSV41_DEEP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("DSV41_DEEP_PORT", "8889")))
    ap.add_argument("--upstream", default=os.environ.get("DSV41_UPSTREAM", "http://127.0.0.1:8888"))
    ap.add_argument("--upstream-model", default=os.environ.get("DSV41_UPSTREAM_MODEL", "DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--deep-n", type=int, default=int(os.environ.get("DSV41_DEEP_N", "3")))
    ap.add_argument("--max-n", type=int, default=int(os.environ.get("DSV41_MAX_N", "4")))
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("DSV41_DEEP_CONCURRENCY", "1")))
    ap.add_argument("--branch-max-tokens", type=int, default=int(os.environ.get("DSV41_BRANCH_MAX_TOKENS", "4096")))
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("DSV41_DEEP_TIMEOUT", "600")))
    ap.add_argument("--no-progress", action="store_true", help="Disable live reasoning_content progress lines in SSE")
    ap.add_argument("--no-verify", action="store_true", help="Disable Docker --network none code verification")
    ap.add_argument("--no-sstar", action="store_true", help="Disable S* / CodeT test synthesis")
    ap.add_argument("--no-math-oracle", action="store_true", help="Disable Docker SymPy/Python math oracle")
    ap.add_argument("--py-image", default=os.environ.get("DSV41_SANDBOX_PY_IMAGE", "local/pytorch:26.07-py3"))
    ap.add_argument("--cpp-image", default=os.environ.get("DSV41_SANDBOX_CPP_IMAGE", "local/pytorch:26.07-py3"))
    ap.add_argument("--fallback-py-image", default=os.environ.get("DSV41_SANDBOX_FALLBACK_PY_IMAGE", "python:3.12-slim"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    stream_progress = (not args.no_progress) and os.environ.get("DSV41_DEEP_PROGRESS", "1") != "0"
    verify_code = (not args.no_verify) and os.environ.get("DSV41_DEEP_VERIFY", "1") != "0"
    sstar_enabled = (not args.no_sstar) and os.environ.get("DSV41_DEEP_SSTAR", "1") != "0"
    math_oracle_enabled = (not args.no_math_oracle) and os.environ.get("DSV41_DEEP_MATH_ORACLE", "1") != "0"
    cfg = ProxyConfig(
        upstream_url=args.upstream,
        upstream_model=args.upstream_model,
        deep_n=args.deep_n,
        max_n=args.max_n,
        concurrency=args.concurrency,
        branch_max_tokens=args.branch_max_tokens,
        timeout_s=args.timeout,
        stream_progress=stream_progress,
        verify_code=verify_code,
        py_image=args.py_image,
        cpp_image=args.cpp_image,
        fallback_py_image=args.fallback_py_image,
        sstar_enabled=sstar_enabled,
        math_oracle_enabled=math_oracle_enabled,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(cfg))

    def handle_sig(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"[dsv41-deep] signal {signum}, shutting down...\n")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)
    sys.stderr.write(
        f"[dsv41-deep] v{VERSION} listening on http://{args.host}:{args.port} -> {cfg.upstream_url} "
        f"(model={cfg.upstream_model}, deep_n={cfg.deep_n}, max_n={cfg.max_n}, concurrency={cfg.concurrency}, "
        f"progress={cfg.stream_progress}, sandbox_verify={cfg.verifier.enabled}, sstar={cfg.sstar_enabled}, "
        f"math_oracle={cfg.math_oracle_enabled}, py_img={args.py_image}, cpp_img={args.cpp_image})\n"
    )
    sys.stderr.flush()
    server.serve_forever()


if __name__ == "__main__":
    main()
