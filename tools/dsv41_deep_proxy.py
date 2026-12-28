#!/usr/bin/env python3
"""
dsv41-deep: Test-Time Scaling ("Neon-mode") OpenAI-compatible proxy for
DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark (TensorFold).

Models exposed on /v1/models:
  - DeepSeek-V4.1-Flash-1214  (pass-through, 0 overhead)
  - dsv41-fast                (pass-through alias)
  - dsv41-deep                (N=3 diverse branches + consensus fast-path + cross-critique synthesis)
  - dsv41-max                 (N=4 diverse branches + dedicated adversarial critic + final synthesis)

Design choices for 2x DGX Spark (GB10, DSpine2-b8 v3 @ 109-174 tok/s, 0xMagnus Looped v2):
  - Defaults to sequential branch execution (CONCURRENCY=1) so TensorFold stays at peak C=1
    DSpine2-b8 throughput and reuses the shared KV-prefix cache (~0.35 s warm prefill) with
    zero multi-stream memory pressure.
  - Full SSE streaming support: sends SSE keepalives during candidate generation and streams
    the final synthesized response live token-by-token.
  - Full OpenAI tool-call compatibility (preserves tools / tool_choice / parallel_tool_calls).
  - Zero external dependencies (Python 3.10+ stdlib only, ~15 MiB RSS).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import http.client
import http.server
import json
import os
import re
import signal
import socketserver
import sys
import threading
import time
import urllib.parse
from typing import Any

VERSION = "1.0.0"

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
    "You are given the user's request and multiple independent candidate solutions generated for it. "
    "Your job:\n"
    "1. Critically compare every candidate: find bugs, contradictions, math/logic slips, missing edge cases, or unsafe assumptions.\n"
    "2. Where candidates disagree, re-derive the exact truth from first principles.\n"
    "3. Produce ONE authoritative, complete, directly usable final response in the exact language of the user's request.\n"
    "Do NOT mention 'Candidate 1/2/3' or internal synthesis scaffolding unless the user asked for a comparison. "
    "Just output the single strongest, verified answer."
)

CRITIC_SYSTEM = (
    "You are an adversarial technical reviewer. Inspect the candidate solutions to the user's request. "
    "List concrete bugs, edge-case failures, math errors, security issues, contradictions between candidates, "
    "and which elements of which candidates are verified correct. Be terse, precise, and concrete."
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
        self.consensus_shortcuts = 0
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
                "consensus_shortcuts": self.consensus_shortcuts,
                "errors_total": self.errors_total,
            }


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
    tool_calls = msg.get("tool_calls")
    if len(content) > max_chars:
        content = content[: max_chars - 64] + "\n...[truncated for synthesis]..."
    return {
        "content": content,
        "tool_calls": tool_calls,
        "finish_reason": choices[0].get("finish_reason"),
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
    # Exact match on non-trivial concise answers (short facts, numbers, single commands)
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


def post_json(
    upstream: urllib.parse.ParseResult,
    path: str,
    payload: dict[str, Any],
    timeout: float,
    auth_header: str | None = None,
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
        return resp.status, data
    finally:
        conn.close()


def inject_lens(messages: list[dict[str, Any]], lens_instruction: str) -> list[dict[str, Any]]:
    msgs = copy.deepcopy(messages)
    # Keep shared KV prefix intact by appending the subtle lens instruction only to a trailing system/user hint
    # OR keeping prefix identical up to the last message!
    # Appending to the final user message preserves 100% of the conversation's KV prefix!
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


def aggregate_usage(usages: list[dict[str, Any] | None]) -> dict[str, int]:
    pt = ct = tt = 0
    for u in usages:
        if not isinstance(u, dict):
            continue
        pt += int(u.get("prompt_tokens") or 0)
        ct += int(u.get("completion_tokens") or 0)
        tt += int(u.get("total_tokens") or 0)
    if tt == 0:
        tt = pt + ct
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}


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
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.upstream = urllib.parse.urlparse(self.upstream_url)
        self.upstream_model = upstream_model
        self.deep_n = max(2, min(deep_n, len(DEEP_LENSES)))
        self.max_n = max(2, min(max_n, len(DEEP_LENSES)))
        self.concurrency = max(1, concurrency)
        self.branch_max_tokens = branch_max_tokens
        self.timeout_s = timeout_s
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

        def _passthrough(self, method: str, body: bytes, override_model: str | None = None) -> None:
            cfg.stats.inc("passthrough_total")
            if override_model and body:
                try:
                    data = json.loads(body.decode("utf-8"))
                    if isinstance(data, dict):
                        data["model"] = override_model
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
                        chunk = resp.read(1024)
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
                # Check upstream health too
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
                        "upstream": cfg.upstream_url,
                        "upstream_model": cfg.upstream_model,
                        "upstream_health": up_info,
                        "modes": {
                            "dsv41-fast": "passthrough",
                            "dsv41-deep": f"N={cfg.deep_n} diverse drafts + consensus + synthesis",
                            "dsv41-max": f"N={cfg.max_n} diverse drafts + critic + synthesis",
                        },
                        "stats": cfg.stats.snapshot(),
                    },
                )
                return

            if self.path == "/v1/models":
                now = int(time.time())
                models = [
                    {"id": cfg.upstream_model, "object": "model", "created": now, "owned_by": "local-spark"},
                    {"id": "dsv41-fast", "object": "model", "created": now, "owned_by": "dsv41-deep-proxy"},
                    {"id": "dsv41-deep", "object": "model", "created": now, "owned_by": "dsv41-deep-proxy"},
                    {"id": "dsv41-max", "object": "model", "created": now, "owned_by": "dsv41-deep-proxy"},
                ]
                self._send_json(200, {"object": "list", "data": models})
                return

            self._passthrough("GET", b"")

        def do_POST(self) -> None:
            cfg.stats.inc("requests_total")
            body = self._read_body()
            if self.path.split("?")[0] != "/v1/chat/completions":
                self._passthrough("POST", body)
                return

            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "invalid_request_error"}})
                return

            model = str(req.get("model") or "")
            if model not in ("dsv41-deep", "dsv41-max"):
                override = cfg.upstream_model if model == "dsv41-fast" else None
                self._passthrough("POST", body, override_model=override)
                return

            self._handle_tts(req, mode=model)

        def _handle_tts(self, req: dict[str, Any], mode: str) -> None:
            t0 = time.monotonic()
            is_max = mode == "dsv41-max"
            cfg.stats.inc("max_total" if is_max else "deep_total")
            stream_out = bool(req.get("stream"))
            auth_header = self.headers.get("Authorization")
            messages = req.get("messages") or []
            has_tools = bool(req.get("tools")) and req.get("tool_choice") != "none"

            # Determine N branches (trim slightly for tool turns to stay snappy while still double-checking)
            n_branches = cfg.max_n if is_max else cfg.deep_n
            if has_tools and not is_max:
                n_branches = min(n_branches, 2)
            req_max_tokens = req.get("max_tokens") or req.get("max_completion_tokens")
            if isinstance(req_max_tokens, int) and req_max_tokens <= 256 and not is_max:
                n_branches = min(n_branches, 2)

            # For streaming requests, open SSE immediately and send heartbeat comments while drafting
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

            # Build candidate request base (non-streaming for branch drafts)
            base_branch = copy.deepcopy(req)
            base_branch["model"] = cfg.upstream_model
            base_branch["stream"] = False
            base_branch.pop("stream_options", None)
            if not req_max_tokens:
                base_branch["max_tokens"] = cfg.branch_max_tokens
            elif isinstance(req_max_tokens, int):
                base_branch["max_tokens"] = min(req_max_tokens, cfg.branch_max_tokens)

            lenses = DEEP_LENSES[:n_branches]
            raw_responses: list[tuple[str, dict[str, Any]]] = []
            candidates: list[tuple[str, dict[str, Any]]] = []
            usages: list[dict[str, Any] | None] = []
            consensus_hit = False

            def run_one_branch(idx_lens: tuple[int, tuple[str, float, int, str]]) -> tuple[str, int, dict[str, Any]]:
                _, (name, temp, seed, instr) = idx_lens
                p = copy.deepcopy(base_branch)
                p["messages"] = inject_lens(messages, instr)
                p["temperature"] = temp
                p["seed"] = seed
                status, data = post_json(cfg.upstream, "/v1/chat/completions", p, cfg.timeout_s, auth_header)
                return name, status, data

            try:
                if cfg.concurrency == 1:
                    for idx, lens in enumerate(lenses):
                        sse_comment(f"{mode}: branch {idx + 1}/{len(lenses)} ({lens[0]})")
                        name, status, data = run_one_branch((idx, lens))
                        if status != 200:
                            if not sse_opened:
                                self._send_json(status, data)
                            return
                        raw_responses.append((name, data))
                        cand = extract_candidate_summary(data)
                        candidates.append((name, cand))
                        usages.append(data.get("usage"))
                        # Early consensus fast-path after first 2 branches on dsv41-deep
                        if not is_max and len(candidates) == 2 and candidates_agree(candidates[0][1], candidates[1][1]):
                            consensus_hit = True
                            cfg.stats.inc("consensus_shortcuts")
                            break
                else:
                    sse_comment(f"{mode}: running {len(lenses)} branches (concurrency={cfg.concurrency})")
                    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.concurrency) as ex:
                        futs = [ex.submit(run_one_branch, (i, l)) for i, l in enumerate(lenses)]
                        for fut in futs:
                            name, status, data = fut.result()
                            if status != 200:
                                if not sse_opened:
                                    self._send_json(status, data)
                                return
                            raw_responses.append((name, data))
                            candidates.append((name, extract_candidate_summary(data)))
                            usages.append(data.get("usage"))
            except Exception as exc:
                cfg.stats.inc("errors_total")
                if not sse_opened:
                    self._send_json(502, {"error": {"message": f"{mode} branch failed: {exc}", "type": "upstream_error"}})
                return

            # Consensus shortcut: emit Branch 1 directly (wrapping as SSE if client requested stream=true)
            if consensus_hit and raw_responses:
                winner = copy.deepcopy(raw_responses[0][1])
                winner["model"] = mode
                winner["usage"] = aggregate_usage(usages)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if stream_out:
                    self._emit_nonstream_as_sse(winner, sse_already_open=sse_opened)
                else:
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

            # Optional dedicated critic stage for dsv41-max
            critic_notes = ""
            if is_max:
                sse_comment(f"{mode}: adversarial critique pass")
                critic_req = {
                    "model": cfg.upstream_model,
                    "stream": False,
                    "temperature": 0.20,
                    "seed": 777,
                    "max_tokens": 2048,
                    "messages": [
                        {"role": "system", "content": CRITIC_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                "Original conversation (latest user ask included):\n"
                                + json.dumps(messages[-4:], ensure_ascii=False)
                                + "\n\nIndependent candidate solutions:\n\n"
                                + format_candidates_block(candidates)
                                + "\n\nIdentify all bugs, disagreements, missing edge cases, and verified facts."
                            ),
                        },
                    ],
                }
                c_status, c_data = post_json(cfg.upstream, "/v1/chat/completions", critic_req, cfg.timeout_s, auth_header)
                if c_status == 200:
                    critic_notes = extract_candidate_summary(c_data, max_chars=6000).get("content") or ""
                    usages.append(c_data.get("usage"))

            # Stage 2: Synthesis pass
            sse_comment(f"{mode}: synthesizing final verified response")
            synth_req = copy.deepcopy(req)
            synth_req["model"] = cfg.upstream_model
            synth_req["temperature"] = min(float(req.get("temperature") or 0.25), 0.25)
            synth_req["seed"] = 999

            synth_sys = TOOL_SYNTHESIS_SYSTEM if has_tools else SYNTHESIS_SYSTEM
            synth_msgs = copy.deepcopy(messages)
            synth_context = (
                "\n\n[Internal candidate solutions for verification & synthesis — do not reference these labels in the final output]\n\n"
                + format_candidates_block(candidates)
            )
            if critic_notes:
                synth_context += "\n\n### Adversarial Critique Notes\n" + critic_notes
            synth_context += "\n\nNow produce the single best, verified final response."

            # Prepend synthesis guidance as system message + attach candidate summary to final turn
            if synth_msgs and synth_msgs[0].get("role") == "system" and isinstance(synth_msgs[0].get("content"), str):
                synth_msgs[0]["content"] = synth_msgs[0]["content"] + "\n\n" + synth_sys
            else:
                synth_msgs.insert(0, {"role": "system", "content": synth_sys})

            # Append candidate context to the last user message (or as an extra user message if last is tool)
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
                self._stream_synthesis(synth_req, mode, auth_header, sse_already_open=sse_opened)
            else:
                synth_req["stream"] = False
                s_status, s_data = post_json(cfg.upstream, "/v1/chat/completions", synth_req, cfg.timeout_s, auth_header)
                if s_status != 200:
                    self._send_json(s_status, s_data)
                    return
                usages.append(s_data.get("usage"))
                s_data["model"] = mode
                s_data["usage"] = aggregate_usage(usages)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                self._send_json(
                    200,
                    s_data,
                    extra_headers={
                        "X-DSV41-Mode": mode,
                        "X-DSV41-Branches": str(len(candidates)),
                        "X-DSV41-Consensus": "false",
                        "X-DSV41-Elapsed-Ms": str(elapsed_ms),
                    },
                )

        def _emit_nonstream_as_sse(self, resp_obj: dict[str, Any], sse_already_open: bool) -> None:
            if not sse_already_open:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            choice = (resp_obj.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            delta: dict[str, Any] = {"role": "assistant"}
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

        def _stream_synthesis(
            self,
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
                conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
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
                            obj["model"] = mode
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
    ap = argparse.ArgumentParser(description="dsv41-deep Test-Time Scaling OpenAI proxy")
    ap.add_argument("--host", default=os.environ.get("DSV41_DEEP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("DSV41_DEEP_PORT", "8889")))
    ap.add_argument("--upstream", default=os.environ.get("DSV41_UPSTREAM", "http://127.0.0.1:8888"))
    ap.add_argument("--upstream-model", default=os.environ.get("DSV41_UPSTREAM_MODEL", "DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--deep-n", type=int, default=int(os.environ.get("DSV41_DEEP_N", "3")))
    ap.add_argument("--max-n", type=int, default=int(os.environ.get("DSV41_MAX_N", "4")))
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("DSV41_DEEP_CONCURRENCY", "1")))
    ap.add_argument("--branch-max-tokens", type=int, default=int(os.environ.get("DSV41_BRANCH_MAX_TOKENS", "4096")))
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("DSV41_DEEP_TIMEOUT", "600")))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ProxyConfig(
        upstream_url=args.upstream,
        upstream_model=args.upstream_model,
        deep_n=args.deep_n,
        max_n=args.max_n,
        concurrency=args.concurrency,
        branch_max_tokens=args.branch_max_tokens,
        timeout_s=args.timeout,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(cfg))

    def handle_sig(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"[dsv41-deep] signal {signum}, shutting down...\n")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)
    sys.stderr.write(
        f"[dsv41-deep] v{VERSION} listening on http://{args.host}:{args.port} -> {cfg.upstream_url} "
        f"(model={cfg.upstream_model}, deep_n={cfg.deep_n}, max_n={cfg.max_n}, concurrency={cfg.concurrency})\n"
    )
    sys.stderr.flush()
    server.serve_forever()


if __name__ == "__main__":
    main()
