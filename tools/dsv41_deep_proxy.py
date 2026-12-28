#!/usr/bin/env python3
"""
dsv41-deep v2.0: Test-Time Scaling ("Neon-mode") OpenAI-compatible proxy for
DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark (TensorFold).

Endpoints supported:
  - /v1/chat/completions  (dsh web, OpenAI Chat clients, streaming & non-streaming)
  - /v1/responses         (Codex CLI/App, OpenAI Responses clients, streaming & non-streaming)
  - /v1/models, /health

Models exposed on /v1/models:
  - DeepSeek-V4.1-Flash-1214  (pass-through, 0 overhead)
  - dsv41-fast                (pass-through alias)
  - dsv41-deep                (N=3 diverse branches + consensus fast-path + Docker sandbox code verify + synthesis)
  - dsv41-max                 (N=4 diverse branches + Docker sandbox verify + adversarial critic + synthesis)

v2.0 upgrades:
  - Live progress streamed into `delta.reasoning_content` during SSE streaming so UIs like dsh web
    display real-time branch/verification/synthesis status instead of a blank spinner.
  - Execution-in-the-Loop Docker sandbox verifier (`--network none`, `--read-only`, `--cap-drop ALL`,
    unprivileged user, CPU/RAM/PID/time caps) for Python, C++, C, and Bash candidate snippets before synthesis.
  - Native `/v1/responses` Test-Time Scaling support for Codex alongside `/v1/chat/completions`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import http.client
import http.server
import json
import os
import random
import re
import shutil
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import Any

VERSION = "3.1.0"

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

SYNTHESIS_SYSTEM = (
    "You are the final verification and synthesis pass for an expert engineering system. "
    "You are given the user's request, multiple independent candidate solutions, and (when code was produced) "
    "real compiler/runtime output from an isolated execution sandbox. "
    "Your job:\n"
    "1. Critically compare every candidate: find bugs, contradictions, math/logic slips, missing edge cases, or unsafe assumptions.\n"
    "2. Trust real compiler/sandbox errors and outputs strictly over speculation: fix every compiler error, warning, or runtime failure observed in the sandbox.\n"
    "3. Where candidates disagree, re-derive the exact truth from first principles.\n"
    "4. Produce ONE authoritative, complete, directly usable final response in the exact language of the user's request.\n"
    "Do NOT mention 'Candidate 1/2/3' or internal synthesis scaffolding unless the user asked for a comparison. "
    "Just output the single strongest, verified answer."
)

CRITIC_SYSTEM = (
    "You are an adversarial technical reviewer. Inspect the candidate solutions and any sandbox compiler/test results "
    "for the user's request. List concrete bugs, compiler/runtime failures, edge-case failures, math errors, "
    "security issues, contradictions between candidates, and which elements are verified correct. Be terse and precise."
)

TOOL_SYNTHESIS_SYSTEM = (
    "You are the final decision and verification pass for an agent with tools. "
    "Review the candidate reasoning/tool-call proposals below for the user's request. "
    "Catch wrong arguments, missing flags, unsafe assumptions, or better next steps, "
    "and emit the single best next tool call(s) or final response."
)


class Stats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.passthrough_total = 0
        self.deep_total = 0
        self.max_total = 0
        self.responses_tts_total = 0
        self.grammar_fallbacks = 0
        self.effort_xhigh_total = 0
        self.effort_max_total = 0
        self.consensus_shortcuts = 0
        self.verifications_run = 0
        self.verifications_passed = 0
        self.verifications_failed = 0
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
                "responses_tts_total": self.responses_tts_total,
                "grammar_fallbacks": self.grammar_fallbacks,
                "effort_xhigh_total": self.effort_xhigh_total,
                "effort_max_total": self.effort_max_total,
                "consensus_shortcuts": self.consensus_shortcuts,
                "verifications_run": self.verifications_run,
                "verifications_passed": self.verifications_passed,
                "verifications_failed": self.verifications_failed,
                "errors_total": self.errors_total,
            }


# ---------- Hardened Docker Execution-in-the-Loop Verifier ----------

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+#.-]*)\s*\n(.*?)```", re.S)

LANG_MAP = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "c": "c",
    "sh": "bash",
    "bash": "bash",
    "shell": "bash",
}

PYTHON_RUN_SKIP_RE = re.compile(
    r"\b(input\s*\(|urllib|requests|httpx|aiohttp|socket|subprocess|os\.system|open\s*\([^)]*['\"][wa]|"
    r"flask|fastapi|uvicorn|django|pygame|tkinter|matplotlib\.pyplot\.show|while\s+True)\b",
    re.I,
)


def extract_verifiable_code(text: str) -> tuple[str, str] | None:
    """Return (normalized_lang, code) for the primary verifiable code fence in `text`, or None."""
    if not text or "```" not in text:
        return None
    best: tuple[int, str, str] | None = None
    for m in FENCE_RE.finditer(text):
        raw_lang = (m.group(1) or "").strip().lower()
        lang = LANG_MAP.get(raw_lang)
        if not lang:
            continue
        code = m.group(2).strip()
        if len(code) < 24 or len(code) > 32768:
            continue
        # Prefer compiled/executable languages over tiny shell snippets, and longer complete snippets
        weight = len(code) + (500 if lang in ("cpp", "c", "python") else 0)
        if lang in ("cpp", "c") and "main(" in code:
            weight += 1000
        if lang == "python" and ("def " in code or "class " in code or "assert " in code):
            weight += 500
        if best is None or weight > best[0]:
            best = (weight, lang, code)
    return (best[1], best[2]) if best else None


class SandboxVerifier:
    """Runs candidate code snippets in hardened ephemeral Docker containers (--network none)."""

    def __init__(
        self,
        enabled: bool = True,
        py_image: str = "python:3.12-slim",
        cpp_image: str = "local/pytorch:26.07-py3",
        timeout_s: float = 12.0,
    ) -> None:
        self.enabled = enabled and (shutil.which("docker") is not None)
        self.py_image = py_image
        self.cpp_image = cpp_image
        self.timeout_s = timeout_s
        self._has_py_img: bool | None = None
        self._has_cpp_img: bool | None = None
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

    def _check_images(self) -> None:
        with self._lock:
            if self._has_py_img is None:
                self._has_py_img = self._image_exists(self.py_image)
            if self._has_cpp_img is None:
                self._has_cpp_img = self._image_exists(self.cpp_image)

    def verify_snippet(self, lang: str, code: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        self._check_images()

        if lang in ("python", "bash"):
            image = self.py_image if self._has_py_img else (self.cpp_image if self._has_cpp_img else None)
        else:
            image = self.cpp_image if self._has_cpp_img else None
        if not image:
            return None

        if lang == "python":
            should_exec = (
                bool(re.search(r"\b(assert\b|print\s*\(|if\s+__name__|unittest\.main)", code))
                and not PYTHON_RUN_SKIP_RE.search(code)
            )
            inner_cmd = (
                "cat > /tmp/cand.py && python3 -m py_compile /tmp/cand.py"
                + (" && timeout 5 python3 -I /tmp/cand.py" if should_exec else "")
            )
            mode = "compile+run" if should_exec else "py_compile"
        elif lang == "cpp":
            has_main = bool(re.search(r"\bint\s+main\s*\(", code))
            if has_main:
                inner_cmd = (
                    "cat > /tmp/cand.cpp && "
                    "g++ -std=c++20 -Wall -Wextra -Werror=return-type -O2 /tmp/cand.cpp -pthread -o /tmp/a.out && "
                    "timeout 5 /tmp/a.out"
                )
                mode = "g++20+run"
            else:
                inner_cmd = (
                    "cat > /tmp/cand.cpp && "
                    "g++ -std=c++20 -Wall -Wextra -Werror=return-type -fsyntax-only /tmp/cand.cpp"
                )
                mode = "g++20-syntax"
        elif lang == "c":
            has_main = bool(re.search(r"\bint\s+main\s*\(", code))
            if has_main:
                inner_cmd = (
                    "cat > /tmp/cand.c && "
                    "gcc -std=c17 -Wall -Wextra -Werror=return-type -O2 /tmp/cand.c -pthread -lm -o /tmp/a.out && "
                    "timeout 5 /tmp/a.out"
                )
                mode = "gcc17+run"
            else:
                inner_cmd = (
                    "cat > /tmp/cand.c && "
                    "gcc -std=c17 -Wall -Wextra -Werror=return-type -fsyntax-only /tmp/cand.c"
                )
                mode = "gcc17-syntax"
        elif lang == "bash":
            inner_cmd = "cat > /tmp/cand.sh && bash -n /tmp/cand.sh"
            mode = "bash-n"
        else:
            return None

        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,exec,size=64m",
            "--memory",
            "512m",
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
        try:
            proc = subprocess.run(
                cmd,
                input=code.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_s,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            stdout = proc.stdout.decode("utf-8", errors="replace").strip()
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            return {
                "lang": lang,
                "mode": mode,
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "elapsed_ms": elapsed_ms,
                "stdout": stdout[:800],
                "stderr": stderr[:1200],
            }
        except subprocess.TimeoutExpired:
            return {
                "lang": lang,
                "mode": mode,
                "ok": False,
                "returncode": 124,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "stdout": "",
                "stderr": f"sandbox timed out after {self.timeout_s:.0f}s",
            }
        except Exception as exc:
            return {
                "lang": lang,
                "mode": mode,
                "ok": False,
                "returncode": -1,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "stdout": "",
                "stderr": f"sandbox runner error: {exc}",
            }


def verify_candidates(
    verifier: SandboxVerifier | None,
    candidates: list[tuple[str, dict[str, Any]]],
    stats: Stats,
) -> list[dict[str, Any] | None]:
    if not verifier or not verifier.enabled:
        return [None] * len(candidates)
    results: list[dict[str, Any] | None] = []
    for _, cand in candidates:
        if cand.get("tool_calls"):
            results.append(None)
            continue
        extracted = extract_verifiable_code(cand.get("content") or "")
        if not extracted:
            results.append(None)
            continue
        lang, code = extracted
        res = verifier.verify_snippet(lang, code)
        if res is not None:
            stats.inc("verifications_run")
            stats.inc("verifications_passed" if res["ok"] else "verifications_failed")
        results.append(res)
    return results


def format_verification_block(verifications: list[dict[str, Any] | None]) -> str:
    lines: list[str] = []
    for idx, v in enumerate(verifications, 1):
        if not v:
            continue
        status = "PASS" if v["ok"] else f"FAIL (exit={v['returncode']})"
        entry = [f"- **Candidate {idx}** (`{v['lang']}` / `{v['mode']}`, {v['elapsed_ms']} ms): **{status}**"]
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
        parts.append(f"C{idx}={v['lang']}:{'PASS' if v['ok'] else 'FAIL'}")
    return ", ".join(parts)


# ---------- Candidate Parsing, Consensus & Request Helpers ----------

def normalize_for_consensus(text: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def extract_candidate_summary(resp: dict[str, Any], max_chars: int = 12000) -> dict[str, Any]:
    choices = resp.get("choices") or []
    if not choices:
        return {"content": "", "tool_calls": None, "finish_reason": None}
    msg = choices[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        rc = str(msg["reasoning_content"]).strip()
        content = "[truncated inside thinking; tail of reasoning]\n" + rc[-2500:]
    tool_calls = msg.get("tool_calls")
    if len(content) > max_chars:
        content = content[: max_chars - 64] + "\n...[truncated for synthesis]..."
    return {
        "content": content,
        "tool_calls": tool_calls,
        "finish_reason": choices[0].get("finish_reason"),
    }


def extract_responses_summary(resp: dict[str, Any], max_chars: int = 12000) -> dict[str, Any]:
    """Extract text and function_call items from a /v1/responses object."""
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
                    "function": {
                        "name": it.get("name"),
                        "arguments": it.get("arguments"),
                    }
                }
            )
    content = "\n".join(texts).strip()
    if len(content) > max_chars:
        content = content[: max_chars - 64] + "\n...[truncated for synthesis]..."
    return {
        "content": content,
        "tool_calls": tool_calls or None,
        "finish_reason": resp.get("status"),
    }


def candidates_agree(c1: dict[str, Any], c2: dict[str, Any]) -> bool:
    tc1, tc2 = c1.get("tool_calls"), c2.get("tool_calls")
    if tc1 or tc2:
        if not (tc1 and tc2) or len(tc1) != len(tc2):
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
    n1 = normalize_for_consensus(c1.get("content") or "")
    n2 = normalize_for_consensus(c2.get("content") or "")
    if not n1 or not n2:
        return False
    if n1 == n2 and len(n1) <= 600:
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
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Content-Length": str(len(body)),
    }
    if auth_header:
        headers["Authorization"] = auth_header
    conn = make_upstream_conn(upstream, timeout)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {"error": {"message": raw.decode("utf-8", errors="replace"), "type": "upstream_error"}}
        status_code = resp.status
    finally:
        conn.close()
    if is_grammar_limit_400(status_code, data):
        relaxed, changed = relax_tools_for_grammar_limit(payload)
        if changed:
            if stats is not None:
                stats.inc("grammar_fallbacks")
            return post_json(upstream, path, relaxed, timeout, auth_header, stats=None)
    return status_code, data


def inject_lens(messages: list[dict[str, Any]], lens_instruction: str) -> list[dict[str, Any]]:
    msgs = copy.deepcopy(messages)
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            c = msgs[i].get("content")
            note = f"\n\n[Internal reasoning angle: {lens_instruction}]"
            if isinstance(c, str):
                msgs[i]["content"] = c + note
                return msgs
            if isinstance(c, list):
                msgs[i]["content"] = c + [{"type": "text", "text": note}]
                return msgs
    msgs.append({"role": "system", "content": lens_instruction})
    return msgs


def inject_responses_note(inp: Any, note: str) -> Any:
    """Append `note` to the trailing user item of a /v1/responses `input` while preserving KV prefix."""
    if isinstance(inp, str):
        return inp + note
    if isinstance(inp, list):
        items = copy.deepcopy(inp)
        for i in range(len(items) - 1, -1, -1):
            it = items[i]
            if isinstance(it, dict) and it.get("role") == "user":
                c = it.get("content")
                if isinstance(c, str):
                    it["content"] = c + note
                    return items
                if isinstance(c, list):
                    c.append({"type": "input_text", "text": note})
                    return items
        items.append({"role": "user", "content": [{"type": "input_text", "text": note}]})
        return items
    return note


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



def extract_request_effort(req: dict[str, Any], is_responses: bool = False) -> str:
    if is_responses:
        r = req.get("reasoning")
        if isinstance(r, dict) and r.get("effort"):
            return str(r["effort"]).strip().lower()
    val = req.get("reasoning_effort")
    return str(val).strip().lower() if val is not None else ""


def is_trivial_utility_request(req: dict[str, Any], is_responses: bool = False) -> bool:
    """Bypass TTS for title generation, background warm passes (max_tokens==0), and tiny probes."""
    mt = req.get("max_output_tokens") if is_responses else (req["max_tokens"] if req.get("max_tokens") is not None else req.get("max_completion_tokens"))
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


def resolve_effort_route(req: dict[str, Any], model: str, upstream_model: str, is_responses: bool = False) -> tuple[str, str]:
    """Return (route_mode, label):
    - route_mode in ("passthrough", "deep", "max")
    - Supports explicit legacy aliases (dsv41-deep / dsv41-max / dsv41-fast) AND
      effort-aware control on the native model (DeepSeek-V4.1-Flash-1214):
        Off (none) / Minimal / Low / Medium -> passthrough T=1 (73-109 tok/s)
        High                                -> passthrough Looped v2 T=3 -> FAST_T1
        Xhigh                               -> Neon-Mode Deep (N=3 + Docker verify + Looped v2 synthesis;
                                               mid-loop tool turns use fast high Looped v2 passthrough)
        Max                                 -> Neon-Mode Max (N=4 + Docker verify + Critic + Looped v2 synthesis;
                                               mid-loop tool turns use N=2 consensus deep pass)
    """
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

    if effort == "xhigh":
        if mid_tool:
            return "passthrough", "xhigh-tool-step->high"
        return "deep", "Xhigh · Neon-Mode Deep"
    if effort == "max":
        if mid_tool:
            return "deep", "Max · Tool-Step Check"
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
        py_image: str = "python:3.12-slim",
        cpp_image: str = "local/pytorch:26.07-py3",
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
        self.verifier = SandboxVerifier(enabled=verify_code, py_image=py_image, cpp_image=cpp_image)
        self.stats = Stats()


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(cfg: ProxyConfig):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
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
            parsed_data: dict[str, Any] | None = None
            if method == "POST" and body:
                try:
                    data = json.loads(body.decode("utf-8"))
                    if isinstance(data, dict):
                        modified = False
                        if override_model:
                            data["model"] = override_model
                            modified = True
                        if override_effort:
                            if is_responses:
                                r = data.get("reasoning") if isinstance(data.get("reasoning"), dict) else {}
                                r = dict(r)
                                r["effort"] = override_effort
                                data["reasoning"] = r
                            else:
                                data["reasoning_effort"] = override_effort
                            modified = True
                        if not is_responses and data.get("seed") is None:
                            data["seed"] = random.randint(1, 2147483647)
                            modified = True
                        parsed_data = data
                        if modified:
                            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                except Exception:
                    pass
            conn = make_upstream_conn(cfg.upstream, cfg.timeout_s)
            try:
                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("host", "content-length", "connection", "transfer-encoding"):
                        continue
                    fwd_headers[k] = v
                if body:
                    fwd_headers["Content-Length"] = str(len(body))
                conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
                resp = conn.getresponse()
                self.send_response(resp.status)
                is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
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
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    if not has_len:
                        self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as exc:
                cfg.stats.inc("errors_total")
                self._send_json(502, {"error": {"message": f"upstream error: {exc}", "type": "upstream_error"}})
            finally:
                conn.close()

        def do_GET(self) -> None:
            if self.path == "/health":
                up_ok = False
                up_info: Any = None
                conn = make_upstream_conn(cfg.upstream, 5.0)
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
                            "sandbox_verify": cfg.verifier.enabled,
                            "responses_api": True,
                            "concurrency": cfg.concurrency,
                        },
                        "modes": {
                            "none/minimal/low/medium": "passthrough T=1 (73-109 tok/s)",
                            "high": "passthrough Looped v2 T=3 -> FAST_T1",
                            "xhigh": f"Neon-Mode Deep (N={cfg.deep_n} + consensus + Docker verify + Looped v2 synthesis)",
                            "max": f"Neon-Mode Max (N={cfg.max_n} + Docker verify + Critic + Looped v2 synthesis)",
                        },
                        "stats": cfg.stats.snapshot(),
                    },
                )
                return

            if self.path == "/v1/models":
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
                override_e = "high" if route_label == "xhigh-tool-step->high" else None
                self._passthrough("POST", body, override_model=override_m, override_effort=override_e, is_responses=is_resp)
                return

            if route_mode == "max":
                cfg.stats.inc("effort_max_total")
            else:
                cfg.stats.inc("effort_xhigh_total")
            tts_mode = "dsv41-max" if route_mode == "max" else "dsv41-deep"
            if is_resp:
                self._handle_responses_tts(req, mode=tts_mode, response_model=orig_model, progress_label=route_label)
            else:
                self._handle_chat_tts(req, mode=tts_mode, response_model=orig_model, progress_label=route_label)

        # ---------- /v1/chat/completions Test-Time Scaling ----------

        def _handle_chat_tts(
            self,
            req: dict[str, Any],
            mode: str,
            response_model: str | None = None,
            progress_label: str | None = None,
        ) -> None:
            t0 = time.monotonic()
            is_max = mode == "dsv41-max"
            out_model = response_model or mode
            plabel = progress_label or mode
            cfg.stats.inc("max_total" if is_max else "deep_total")
            stream_out = bool(req.get("stream"))
            auth_header = self.headers.get("Authorization")
            messages = req.get("messages") or []
            has_tools = bool(req.get("tools")) and req.get("tool_choice") != "none"

            progress_hdr = (self.headers.get("X-DSV41-Progress") or "").strip().lower()
            emit_progress = cfg.stream_progress and progress_hdr not in ("0", "false", "off")
            verify_hdr = (self.headers.get("X-DSV41-Verify") or "").strip().lower()
            do_verify = cfg.verifier.enabled and verify_hdr not in ("0", "false", "off") and not has_tools

            n_branches = cfg.max_n if is_max else cfg.deep_n
            if has_tools:
                n_branches = min(n_branches, 3 if is_max else 2)
            req_max_tokens = req.get("max_tokens") or req.get("max_completion_tokens")
            if isinstance(req_max_tokens, int) and req_max_tokens <= 256 and not is_max:
                n_branches = min(n_branches, 2)

            sse_opened = False
            sse_lock = threading.Lock()
            stream_id = f"chatcmpl-{mode}-{int(time.time() * 1000)}"
            stream_created = int(time.time())
            sent_role = False

            def open_sse() -> None:
                nonlocal sse_opened
                if sse_opened:
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-DSV41-Mode", mode)
                self.end_headers()
                sse_opened = True

            def sse_progress(msg: str) -> None:
                nonlocal sent_role
                if not stream_out:
                    return
                with sse_lock:
                    open_sse()
                    try:
                        self.wfile.write(f": {msg}\n\n".encode("utf-8"))
                        if emit_progress:
                            delta: dict[str, Any] = {"reasoning_content": msg + "\n"}
                            if not sent_role:
                                delta["role"] = "assistant"
                                sent_role = True
                            chunk = {
                                "id": stream_id,
                                "object": "chat.completion.chunk",
                                "created": stream_created,
                                "model": out_model,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except Exception:
                        pass

            thinking_disabled = (
                isinstance(req.get("chat_template_kwargs"), dict)
                and req["chat_template_kwargs"].get("enable_thinking") is False
            )
            base_branch = copy.deepcopy(req)
            base_branch["model"] = cfg.upstream_model
            base_branch["stream"] = False
            base_branch.pop("stream_options", None)
            # Fast T=1 drafts on dsv41-deep (100+ tok/s) while keeping full Looped v2 T=3 for synthesis;
            # on dsv41-max, drafts also get medium/high with bounded thinking_budget so content is never starved.
            if not thinking_disabled:
                # Always run draft branches at fast T=1 (medium) so Looped v2 T=3 runs on synthesis without 3-4x draft slowdown
                base_branch["reasoning_effort"] = "medium"
                b_think_cap = 2560 if is_max else 1536
                base_branch["thinking_budget"] = min(int(base_branch.get("thinking_budget") or b_think_cap), b_think_cap)
                base_branch["max_tokens"] = min(max(int(req_max_tokens or 0) + b_think_cap, cfg.branch_max_tokens, 5120), 16384)
            else:
                if not req_max_tokens:
                    base_branch["max_tokens"] = cfg.branch_max_tokens
                elif isinstance(req_max_tokens, int):
                    base_branch["max_tokens"] = min(req_max_tokens, cfg.branch_max_tokens)

            lenses = DEEP_LENSES[:n_branches]
            raw_responses: list[tuple[str, dict[str, Any]]] = []
            candidates: list[tuple[str, dict[str, Any]]] = []
            usages: list[dict[str, Any] | None] = []
            consensus_hit = False

            def run_one_branch(idx_lens: tuple[int, tuple[str, float, int, str]]) -> tuple[int, str, int, dict[str, Any], float]:
                idx, (name, temp, seed, instr) = idx_lens
                bt0 = time.monotonic()
                p = copy.deepcopy(base_branch)
                p["messages"] = inject_lens(messages, instr)
                p["temperature"] = temp
                p["seed"] = seed
                status, data = post_json(cfg.upstream, "/v1/chat/completions", p, cfg.timeout_s, auth_header, stats=cfg.stats)
                return idx, name, status, data, time.monotonic() - bt0

            try:
                wave_size = max(1, cfg.concurrency)
                if wave_size == 1:
                    for idx, lens in enumerate(lenses):
                        sse_progress(f"⚡ [{plabel}] Ветка {idx + 1}/{len(lenses)} ({lens[0]})...")
                        _, name, status, data, bdt = run_one_branch((idx, lens))
                        if status != 200:
                            if not sse_opened:
                                self._send_json(status, data)
                            return
                        raw_responses.append((name, data))
                        cand = extract_candidate_summary(data)
                        candidates.append((name, cand))
                        usages.append(data.get("usage"))
                        ctoks = (data.get("usage") or {}).get("completion_tokens") or 0
                        sse_progress(f"  ✓ Ветка {idx + 1}/{len(lenses)} готова ({bdt:.1f}s, {ctoks} tok)")
                        if not is_max and len(candidates) == 2 and candidates_agree(candidates[0][1], candidates[1][1]):
                            consensus_hit = True
                            cfg.stats.inc("consensus_shortcuts")
                            sse_progress(f"⚡ [{plabel}] Консенсус 2/2 — отдаём проверенный ответ напрямую")
                            break
                else:
                    # Wave-parallel execution (e.g. C=2 on 2-slot TensorFold): preserves early 2/2 consensus and live progress
                    with concurrent.futures.ThreadPoolExecutor(max_workers=wave_size) as ex:
                        for w_start in range(0, len(lenses), wave_size):
                            wave = [(w_start + j, lenses[w_start + j]) for j in range(min(wave_size, len(lenses) - w_start))]
                            if len(wave) > 1:
                                names = ", ".join(l[0] for _, l in wave)
                                sse_progress(f"⚡ [{plabel}] Параллельно ветки {wave[0][0] + 1}–{wave[-1][0] + 1}/{len(lenses)} (C={len(wave)}: {names})...")
                            else:
                                sse_progress(f"⚡ [{plabel}] Ветка {wave[0][0] + 1}/{len(lenses)} ({wave[0][1][0]})...")
                            futs = [ex.submit(run_one_branch, item) for item in wave]
                            wave_results: list[tuple[int, str, int, dict[str, Any], float]] = []
                            for fut in concurrent.futures.as_completed(futs):
                                r_idx, name, status, data, bdt = fut.result()
                                if status != 200:
                                    if not sse_opened:
                                        self._send_json(status, data)
                                    return
                                ctoks = (data.get("usage") or {}).get("completion_tokens") or 0
                                sse_progress(f"  ✓ Ветка {r_idx + 1}/{len(lenses)} ({name}) готова ({bdt:.1f}s, {ctoks} tok)")
                                wave_results.append((r_idx, name, status, data, bdt))
                            wave_results.sort(key=lambda x: x[0])
                            for _, name, _, data, _ in wave_results:
                                raw_responses.append((name, data))
                                candidates.append((name, extract_candidate_summary(data)))
                                usages.append(data.get("usage"))
                            if not is_max and len(candidates) == 2 and candidates_agree(candidates[0][1], candidates[1][1]):
                                consensus_hit = True
                                cfg.stats.inc("consensus_shortcuts")
                                sse_progress(f"⚡ [{plabel}] Консенсус 2/2 — отдаём проверенный ответ напрямую")
                                break
            except Exception as exc:
                cfg.stats.inc("errors_total")
                if not sse_opened:
                    self._send_json(502, {"error": {"message": f"{mode} branch failed: {exc}", "type": "upstream_error"}})
                return

            if consensus_hit and raw_responses:
                winner = copy.deepcopy(raw_responses[0][1])
                winner["model"] = out_model
                winner["usage"] = aggregate_usage(usages)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if stream_out:
                    self._emit_nonstream_as_sse(winner, sse_already_open=sse_opened, sent_role=sent_role)
                else:
                    self._send_json(
                        200,
                        winner,
                        extra_headers={
                            "X-DSV41-Mode": mode,
                            "X-DSV41-Branches": str(len(candidates)),
                            "X-DSV41-Consensus": "true",
                            "X-DSV41-Verified": "skipped",
                            "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                        },
                    )
                return

            # Execution-in-the-Loop Docker sandbox code verification
            verifications: list[dict[str, Any] | None] = []
            verify_block = ""
            verify_tag = "none"
            if do_verify:
                verifications = verify_candidates(cfg.verifier, candidates, cfg.stats)
                verify_block = format_verification_block(verifications)
                if verify_block:
                    verify_tag = format_verification_oneline(verifications)
                    sse_progress(f"🧪 [{plabel}] Sandbox verify (Docker --network none): {verify_tag}")

            # Optional dedicated critic stage for dsv41-max
            critic_notes = ""
            if is_max:
                sse_progress(f"🔍 [{plabel}] Adversarial Critic проверяет все {len(candidates)} ветки...")
                critic_prompt = (
                    "Original conversation (latest user ask included):\n"
                    + json.dumps(messages[-4:], ensure_ascii=False)
                    + "\n\nIndependent candidate solutions:\n\n"
                    + format_candidates_block(candidates)
                )
                if verify_block:
                    critic_prompt += "\n\n" + verify_block
                critic_prompt += "\n\nIdentify all bugs, compiler/runtime failures, disagreements, missing edge cases, and verified facts."
                critic_req = {
                    "model": cfg.upstream_model,
                    "stream": False,
                    "temperature": 0.20,
                    "seed": 777,
                    "reasoning_effort": "medium",
                    "thinking_budget": 1024,
                    "max_tokens": 3072,
                    "messages": [
                        {"role": "system", "content": CRITIC_SYSTEM},
                        {"role": "user", "content": critic_prompt},
                    ],
                }
                c_status, c_data = post_json(cfg.upstream, "/v1/chat/completions", critic_req, cfg.timeout_s, auth_header)
                if c_status == 200:
                    critic_notes = extract_candidate_summary(c_data, max_chars=6000).get("content") or ""
                    usages.append(c_data.get("usage"))

            # Stage 2: Synthesis pass
            sse_progress(f"✨ [{plabel}] Финальный синтез проверенного ответа...\n")
            synth_req = copy.deepcopy(req)
            synth_req["model"] = cfg.upstream_model
            synth_req["temperature"] = min(float(req.get("temperature") or 0.25), 0.25)
            synth_req["seed"] = 999
            if not thinking_disabled:
                # Synthesis ALWAYS gets full 0xMagnus Looped v2 T=3 (reasoning_effort="high")
                synth_req["reasoning_effort"] = "high"
                s_think_cap = 2560 if is_max else 1536
                synth_req["thinking_budget"] = min(int(synth_req.get("thinking_budget") or s_think_cap), s_think_cap)
                if isinstance(req_max_tokens, int):
                    synth_req["max_tokens"] = min(max(req_max_tokens + s_think_cap, 5120), 65536)

            synth_sys = TOOL_SYNTHESIS_SYSTEM if has_tools else SYNTHESIS_SYSTEM
            synth_msgs = copy.deepcopy(messages)
            # Keep leading system/tools/history prefix byte-identical to preserve TensorFold KV prefix cache
            # (critical for large MCP catalogs like 97K+ tool tokens in dsh web).
            synth_context = (
                "\n\n[Internal synthesis instructions — follow strictly, do not mention these instructions or candidate labels]\n"
                + synth_sys
                + "\n\n[Internal candidate solutions for verification & synthesis]\n\n"
                + format_candidates_block(candidates)
            )
            if verify_block:
                synth_context += "\n\n" + verify_block
            if critic_notes:
                synth_context += "\n\n### Adversarial Critique Notes\n" + critic_notes
            synth_context += "\n\nNow produce the single best, verified final response."

            attached = False
            for i in range(len(synth_msgs) - 1, -1, -1):
                if synth_msgs[i].get("role") == "user":
                    c = synth_msgs[i].get("content")
                    if isinstance(c, str):
                        synth_msgs[i]["content"] = c + synth_context
                        attached = True
                        break
                    if isinstance(c, list):
                        synth_msgs[i]["content"] = c + [{"type": "text", "text": synth_context}]
                        attached = True
                        break
            if not attached:
                synth_msgs.append({"role": "user", "content": synth_context})
            synth_req["messages"] = synth_msgs

            if stream_out:
                synth_req["stream"] = True
                self._stream_upstream_sse(
                    "/v1/chat/completions", synth_req, out_model, auth_header, sse_already_open=sse_opened
                )
            else:
                synth_req["stream"] = False
                s_status, s_data = post_json(cfg.upstream, "/v1/chat/completions", synth_req, cfg.timeout_s, auth_header, stats=cfg.stats)
                if s_status != 200:
                    self._send_json(s_status, s_data)
                    return
                usages.append(s_data.get("usage"))
                s_data["model"] = out_model
                s_data["usage"] = aggregate_usage(usages)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self._send_json(
                    200,
                    s_data,
                    extra_headers={
                        "X-DSV41-Mode": mode,
                        "X-DSV41-Branches": str(len(candidates)),
                        "X-DSV41-Consensus": "false",
                        "X-DSV41-Verified": verify_tag,
                        "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                    },
                )

        # ---------- /v1/responses Test-Time Scaling (Codex) ----------

        def _handle_responses_tts(
            self,
            req: dict[str, Any],
            mode: str,
            response_model: str | None = None,
            progress_label: str | None = None,
        ) -> None:
            t0 = time.monotonic()
            is_max = mode == "dsv41-max"
            out_model = response_model or mode
            cfg.stats.inc("max_total" if is_max else "deep_total")
            cfg.stats.inc("responses_tts_total")
            stream_out = bool(req.get("stream"))
            auth_header = self.headers.get("Authorization")
            orig_input = req.get("input")
            has_tools = bool(req.get("tools")) and req.get("tool_choice") != "none"

            verify_hdr = (self.headers.get("X-DSV41-Verify") or "").strip().lower()
            do_verify = cfg.verifier.enabled and verify_hdr not in ("0", "false", "off") and not has_tools

            n_branches = cfg.max_n if is_max else cfg.deep_n
            if has_tools:
                n_branches = min(n_branches, 3 if is_max else 2)

            sse_opened = False

            def sse_comment(text: str) -> None:
                nonlocal sse_opened
                if not stream_out:
                    return
                if not sse_opened:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("X-DSV41-Mode", mode)
                    self.end_headers()
                    sse_opened = True
                try:
                    self.wfile.write(f": {text}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    pass

            base_branch = copy.deepcopy(req)
            base_branch["model"] = cfg.upstream_model
            base_branch["stream"] = False
            base_branch["reasoning"] = {"effort": "medium"}
            max_out = base_branch.get("max_output_tokens")
            base_branch["max_output_tokens"] = min(max(int(max_out or 0) + 1536, cfg.branch_max_tokens, 5120), 16384)

            lenses = DEEP_LENSES[:n_branches]
            raw_responses: list[tuple[str, dict[str, Any]]] = []
            candidates: list[tuple[str, dict[str, Any]]] = []
            usages: list[dict[str, Any] | None] = []
            consensus_hit = False

            def run_one_resp_branch(idx_lens: tuple[int, tuple[str, float, int, str]]) -> tuple[int, str, int, dict[str, Any]]:
                idx, (name, temp, seed, instr) = idx_lens
                p = copy.deepcopy(base_branch)
                p["input"] = inject_responses_note(orig_input, f"\n\n[Internal reasoning angle: {instr}]")
                p["temperature"] = temp
                p["seed"] = seed
                status, data = post_json(cfg.upstream, "/v1/responses", p, cfg.timeout_s, auth_header, stats=cfg.stats)
                return idx, name, status, data

            try:
                wave_size = max(1, cfg.concurrency)
                with concurrent.futures.ThreadPoolExecutor(max_workers=wave_size) as ex:
                    for w_start in range(0, len(lenses), wave_size):
                        wave = [(w_start + j, lenses[w_start + j]) for j in range(min(wave_size, len(lenses) - w_start))]
                        sse_comment(f"{mode} responses wave {wave[0][0] + 1}-{wave[-1][0] + 1}/{len(lenses)} (C={len(wave)})")
                        futs = [ex.submit(run_one_resp_branch, item) for item in wave]
                        wave_res = [f.result() for f in futs]
                        wave_res.sort(key=lambda x: x[0])
                        for _, name, status, data in wave_res:
                            if status != 200:
                                if not sse_opened:
                                    self._send_json(status, data)
                                return
                            raw_responses.append((name, data))
                            candidates.append((name, extract_responses_summary(data)))
                            usages.append(data.get("usage"))
                        if not is_max and len(candidates) == 2 and candidates_agree(candidates[0][1], candidates[1][1]):
                            consensus_hit = True
                            cfg.stats.inc("consensus_shortcuts")
                            break
            except Exception as exc:
                cfg.stats.inc("errors_total")
                if not sse_opened:
                    self._send_json(502, {"error": {"message": f"{mode} responses branch failed: {exc}", "type": "upstream_error"}})
                return

            verify_block = ""
            verify_tag = "none"
            if not consensus_hit and do_verify:
                verifications = verify_candidates(cfg.verifier, candidates, cfg.stats)
                verify_block = format_verification_block(verifications)
                if verify_block:
                    verify_tag = format_verification_oneline(verifications)
                    sse_comment(f"{mode} sandbox verify: {verify_tag}")

            # Non-streaming consensus shortcut
            if consensus_hit and not stream_out and raw_responses:
                winner = copy.deepcopy(raw_responses[0][1])
                winner["model"] = out_model
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self._send_json(
                    200,
                    winner,
                    extra_headers={
                        "X-DSV41-Mode": mode,
                        "X-DSV41-Branches": str(len(candidates)),
                        "X-DSV41-Consensus": "true",
                        "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                    },
                )
                return

            critic_notes = ""
            if is_max and not consensus_hit:
                sse_comment(f"{mode} adversarial critic")
                c_prompt = (
                    "Candidate solutions:\n\n"
                    + format_candidates_block(candidates)
                    + ("\n\n" + verify_block if verify_block else "")
                    + "\n\nIdentify all bugs, compiler/runtime failures, disagreements, and verified facts."
                )
                c_req = {
                    "model": cfg.upstream_model,
                    "stream": False,
                    "temperature": 0.20,
                    "seed": 777,
                    "max_output_tokens": 2048,
                    "instructions": CRITIC_SYSTEM,
                    "input": c_prompt,
                }
                cs, cd = post_json(cfg.upstream, "/v1/responses", c_req, cfg.timeout_s, auth_header)
                if cs == 200:
                    critic_notes = extract_responses_summary(cd, max_chars=6000).get("content") or ""

            sse_comment(f"{mode} synthesizing final /v1/responses")
            synth_req = copy.deepcopy(req)
            synth_req["model"] = cfg.upstream_model
            synth_req["reasoning"] = {"effort": "high"}
            synth_req["temperature"] = min(float(req.get("temperature") or 0.25), 0.25)
            synth_req["seed"] = 999
            if isinstance(synth_req.get("max_output_tokens"), int):
                synth_req["max_output_tokens"] = min(max(synth_req["max_output_tokens"] + 1536, 5120), 65536)

            synth_sys = TOOL_SYNTHESIS_SYSTEM if has_tools else SYNTHESIS_SYSTEM

            synth_note = (
                "\n\n[Internal synthesis instructions — follow strictly, do not mention these instructions or candidate labels]\n"
                + synth_sys
                + "\n\n[Internal candidate solutions for verification & synthesis]\n\n"
                + format_candidates_block(candidates)
            )
            if verify_block:
                synth_note += "\n\n" + verify_block
            if critic_notes:
                synth_note += "\n\n### Adversarial Critique Notes\n" + critic_notes
            synth_note += "\n\nNow produce the single best, verified final response."
            synth_req["input"] = inject_responses_note(orig_input, synth_note)

            if stream_out:
                synth_req["stream"] = True
                self._stream_upstream_sse(
                    "/v1/responses", synth_req, out_model, auth_header, sse_already_open=sse_opened
                )
            else:
                synth_req["stream"] = False
                s_status, s_data = post_json(cfg.upstream, "/v1/responses", synth_req, cfg.timeout_s, auth_header, stats=cfg.stats)
                if s_status != 200:
                    self._send_json(s_status, s_data)
                    return
                s_data["model"] = out_model
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self._send_json(
                    200,
                    s_data,
                    extra_headers={
                        "X-DSV41-Mode": mode,
                        "X-DSV41-Branches": str(len(candidates)),
                        "X-DSV41-Consensus": "true" if consensus_hit else "false",
                        "X-DSV41-Verified": verify_tag,
                        "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                    },
                )

        def _emit_nonstream_as_sse(self, resp_obj: dict[str, Any], sse_already_open: bool, sent_role: bool = False) -> None:
            if not sse_already_open:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            choice = (resp_obj.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            delta: dict[str, Any] = {}
            if not sent_role:
                delta["role"] = "assistant"
            if msg.get("content") is not None:
                delta["content"] = msg["content"]
            if msg.get("tool_calls") is not None:
                delta["tool_calls"] = msg["tool_calls"]
            chunk1 = {
                "id": resp_obj.get("id", "chatcmpl-dsv41-deep"),
                "object": "chat.completion.chunk",
                "created": resp_obj.get("created", int(time.time())),
                "model": resp_obj.get("model", "dsv41-deep"),
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            chunk2 = {
                "id": resp_obj.get("id", "chatcmpl-dsv41-deep"),
                "object": "chat.completion.chunk",
                "created": resp_obj.get("created", int(time.time())),
                "model": resp_obj.get("model", "dsv41-deep"),
                "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}],
                "usage": resp_obj.get("usage"),
            }
            self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _stream_upstream_sse(
            self,
            path: str,
            synth_req: dict[str, Any],
            mode: str,
            auth_header: str | None,
            sse_already_open: bool,
        ) -> None:
            body = json.dumps(synth_req, ensure_ascii=False).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Content-Length": str(len(body)),
            }
            if auth_header:
                headers["Authorization"] = auth_header
            conn = make_upstream_conn(cfg.upstream, cfg.timeout_s)
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                if not sse_already_open:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("X-DSV41-Mode", mode)
                    self.end_headers()
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                        try:
                            obj = json.loads(line[6:].decode("utf-8"))
                            if isinstance(obj, dict):
                                if "model" in obj:
                                    obj["model"] = mode
                                if isinstance(obj.get("response"), dict) and "model" in obj["response"]:
                                    obj["response"]["model"] = mode
                            line = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
                        except Exception:
                            pass
                    self.wfile.write(line)
                    self.wfile.flush()
            except Exception as exc:
                cfg.stats.inc("errors_total")
                err_chunk = {"error": {"message": f"synthesis stream error: {exc}", "type": "upstream_error"}}
                try:
                    self.wfile.write(f"data: {json.dumps(err_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                conn.close()

    return Handler


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="dsv41-deep v2.0 Test-Time Scaling OpenAI proxy")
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
    ap.add_argument("--py-image", default=os.environ.get("DSV41_SANDBOX_PY_IMAGE", "python:3.12-slim"))
    ap.add_argument("--cpp-image", default=os.environ.get("DSV41_SANDBOX_CPP_IMAGE", "local/pytorch:26.07-py3"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    stream_progress = (not args.no_progress) and os.environ.get("DSV41_DEEP_PROGRESS", "1") != "0"
    verify_code = (not args.no_verify) and os.environ.get("DSV41_DEEP_VERIFY", "1") != "0"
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
        f"progress={cfg.stream_progress}, sandbox_verify={cfg.verifier.enabled})\n"
    )
    sys.stderr.flush()
    server.serve_forever()


if __name__ == "__main__":
    main()
