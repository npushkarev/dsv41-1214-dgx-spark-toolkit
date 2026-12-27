#!/usr/bin/env python3
"""Live end-to-end verification suite for v1.6.1+ (TensorFold patches 0160-0165) on 2x DGX Spark.

Verifies:
  1. #329 (0160, TOOL_GRAMMAR=1 auto mode):
     - tool_choice="auto" with strict + non-strict tools invoking tools (whole, SSE stream, and thinking)
     - tool_choice="auto" with tools offered answering a pure prose question
  2. #336 (0161, TOOL_NONE_GRAMMAR=1 + stripSuppressed):
     - Multi-turn coding-review conversation with tools=[bash, read_file], prior tool_calls/results,
       and tool_choice="none" across 5 seeds x 2 modes (thinking enabled + reasoning_effort="none")
     - Asserts 0 empty replies, 0 tool_calls, and 0 leaked DSML tags
  3. #345 (JSON Schema minLength/maxLength + custom format):
     - strict: true tool with minLength=8, maxLength=24, format="uuid-like" (auto + required)
     - Asserts HTTP 200 OK (not 400 refused) and valid tool call matching length constraints
  4. #346/#348 (0162, calibConfigId meta.comm):
     - Inspects newest calib-zig-*.json under cache/state and asserts meta.comm == "roce"
  5. Quick Speed & Memory Snapshot:
     - Warm greedy prose (T=0, 256 tok) tok/s
     - Warm fresh code (T=0, 384 tok) tok/s
     - #338 JsonCopy (write_file copying a 128-line Python module from user message) tok/s
     - ~50K-token cold prefill + warm prompt_memo repeat (TTFT, tensorfold.prefill_seconds,
       3/3 needle recall, and MemAvailable on head + worker before/during/after)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


DSML_LEAK_MARKERS = (
    "\uff5cDSML\uff5c",  # ｜DSML｜
    "< | DSML |",
    "</ | DSML |",
    "<|DSML|",
    "</|DSML|",
)

HAYSTACK_SENTENCES = (
    "Distributed storage engines reconcile write-ahead logs across quorum replicas while bounding tail latency under compaction.",
    "High-frequency telemetry collectors partition ring buffers per NUMA domain to avoid cross-socket cache line invalidations.",
    "Formal verification of asynchronous consensus protocols relies on inductive invariants over monotonically advancing epochs.",
    "Adaptive congestion control estimates bottleneck bandwidth and minimum round-trip propagation delay from packet acknowledgments.",
    "Compiler register allocators balance live-range splitting against spill code insertion inside latency-critical inner loops.",
    "Sparse matrix factorization exploits block structure to preserve L2 cache locality during batched triangular solves.",
    "Cryptographic key rotation protocols decouple envelope encryption keys from immutable cold-archive object manifests.",
    "Kernel memory allocators segregate slab caches by object lifetime to minimize external fragmentation under bursty workloads.",
)

# Exact 128-line realistic Python module for #338 JsonCopy (write_file) benchmark
JSONCOPY_CODE = '''\
"""Sharded TTL cache with tag indexing and bounded memory accounting."""

from __future__ import annotations

import hashlib
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple


@dataclass
class CacheEntry:
    """Single cached payload stored in a shard."""

    key: str
    value: bytes
    expires_at: float
    created_at: float
    hits: int = 0
    size_bytes: int = 0
    tags: Tuple[str, ...] = field(default_factory=tuple)


class ShardedTTLCache:
    """Thread-safe sharded in-memory cache with per-shard byte caps and tags."""

    def __init__(
        self,
        num_shards: int = 16,
        max_bytes_per_shard: int = 64 * 1024 * 1024,
    ) -> None:
        if num_shards <= 0 or (num_shards & (num_shards - 1)) != 0:
            raise ValueError("num_shards must be a positive power of two")
        if max_bytes_per_shard <= 0:
            raise ValueError("max_bytes_per_shard must be positive")
        self.num_shards = num_shards
        self.mask = num_shards - 1
        self.max_bytes_per_shard = max_bytes_per_shard
        self._locks = [threading.RLock() for _ in range(num_shards)]
        self._shards: List[Dict[str, CacheEntry]] = [{} for _ in range(num_shards)]
        self._tag_index: List[Dict[str, Set[str]]] = [{} for _ in range(num_shards)]
        self._bytes = [0 for _ in range(num_shards)]
        self._puts = [0 for _ in range(num_shards)]
        self._evictions = [0 for _ in range(num_shards)]

    def _shard_index(self, key: str) -> int:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        return struct.unpack("<Q", digest)[0] & self.mask

    def get(self, key: str, now: Optional[float] = None) -> Optional[bytes]:
        idx = self._shard_index(key)
        t = time.monotonic() if now is None else now
        with self._locks[idx]:
            entry = self._shards[idx].get(key)
            if entry is None:
                return None
            if entry.expires_at <= t:
                self._evict_locked(idx, key)
                return None
            entry.hits += 1
            return entry.value

    def put(
        self,
        key: str,
        value: bytes,
        ttl_s: float,
        tags: Optional[Iterable[str]] = None,
        now: Optional[float] = None,
    ) -> None:
        if ttl_s <= 0.0:
            self.delete(key)
            return
        idx = self._shard_index(key)
        t = time.monotonic() if now is None else now
        norm_tags = tuple(sorted(set(tags or ())))
        size = len(value) + len(key.encode("utf-8")) + sum(len(x) for x in norm_tags)
        with self._locks[idx]:
            if key in self._shards[idx]:
                self._evict_locked(idx, key)
            while self._bytes[idx] + size > self.max_bytes_per_shard and self._shards[idx]:
                oldest = next(iter(self._shards[idx]))
                self._evict_locked(idx, oldest)
            entry = CacheEntry(
                key=key,
                value=value,
                expires_at=t + ttl_s,
                created_at=t,
                hits=0,
                size_bytes=size,
                tags=norm_tags,
            )
            self._shards[idx][key] = entry
            for tag in norm_tags:
                self._tag_index[idx].setdefault(tag, set()).add(key)
            self._bytes[idx] += size
            self._puts[idx] += 1

    def delete(self, key: str) -> bool:
        idx = self._shard_index(key)
        with self._locks[idx]:
            return self._evict_locked(idx, key)

    def invalidate_tag(self, tag: str) -> int:
        removed = 0
        for idx in range(self.num_shards):
            with self._locks[idx]:
                keys = list(self._tag_index[idx].get(tag, ()))
                for key in keys:
                    if self._evict_locked(idx, key):
                        removed += 1
        return removed

    def _evict_locked(self, idx: int, key: str) -> bool:
        entry = self._shards[idx].pop(key, None)
        if entry is None:
            return False
        self._bytes[idx] -= entry.size_bytes
        self._evictions[idx] += 1
        for tag in entry.tags:
            bucket = self._tag_index[idx].get(tag)
            if bucket is not None:
                bucket.discard(key)
                if not bucket:
                    self._tag_index[idx].pop(tag, None)
        return True
'''


def chat_completions_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def find_dsml_leaks(text: str) -> list[str]:
    if not text:
        return []
    return [m for m in DSML_LEAK_MARKERS if m in text]


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def post_chat(
    endpoint: str,
    payload: dict,
    timeout: int = 300,
    api_key: str = "",
) -> dict:
    """Non-streaming POST /chat/completions capturing HTTP status cleanly."""
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body_bytes,
        headers=_headers(api_key),
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        dt = time.perf_counter() - t0
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return {
            "http_status": e.code,
            "error": err_body[:500],
            "content": "",
            "reasoning": "",
            "tool_calls": [],
            "finish_reason": None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "tensorfold": {},
            "prefill_seconds": None,
            "elapsed_s": round(dt, 4),
        }
    except Exception as e:
        dt = time.perf_counter() - t0
        return {
            "http_status": 0,
            "error": repr(e),
            "content": "",
            "reasoning": "",
            "tool_calls": [],
            "finish_reason": None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "tensorfold": {},
            "prefill_seconds": None,
            "elapsed_s": round(dt, 4),
        }

    dt = time.perf_counter() - t0
    obj = json.loads(raw)
    choice = (obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = obj.get("usage") or {}
    tf = obj.get("tensorfold") or {}
    ptd = usage.get("prompt_tokens_details") or {}
    pf_s = tf.get("prefill_seconds")
    return {
        "http_status": status,
        "error": None,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": ptd.get("cached_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "tensorfold": tf,
        "prefill_seconds": round(float(pf_s), 4) if pf_s is not None else None,
        "elapsed_s": round(dt, 4),
    }


def post_chat_stream(
    endpoint: str,
    payload: dict,
    timeout: int = 300,
    api_key: str = "",
) -> dict:
    """Streaming SSE POST /chat/completions capturing exact TTFT, decode tok/s, and tool_calls."""
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(req_payload).encode("utf-8"),
        headers=_headers(api_key),
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    stream_token_chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_by_index: dict[int, dict] = {}
    usage: dict = {}
    tf: dict = {}
    finish_reason: str | None = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if not data_s or data_s == "[DONE]":
                    if data_s == "[DONE]":
                        break
                    continue
                ev = json.loads(data_s)
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("tensorfold"):
                    tf = ev["tensorfold"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                c_part = delta.get("content") or ""
                r_part = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tc_deltas = delta.get("tool_calls") or []
                if (c_part or r_part or tc_deltas) and t_first is None:
                    t_first = time.perf_counter()
                if c_part or r_part or tc_deltas:
                    stream_token_chunks += 1
                if c_part:
                    content_parts.append(c_part)
                if r_part:
                    reasoning_parts.append(r_part)
                for tcd in tc_deltas:
                    idx = tcd.get("index", 0)
                    slot = tc_by_index.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tcd.get("id"):
                        slot["id"] = tcd["id"]
                    if tcd.get("type"):
                        slot["type"] = tcd["type"]
                    fn = tcd.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
    except urllib.error.HTTPError as e:
        dt = time.perf_counter() - t0
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return {
            "http_status": e.code,
            "error": err_body[:500],
            "content": "",
            "reasoning": "",
            "tool_calls": [],
            "finish_reason": None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "tensorfold": {},
            "prefill_seconds": None,
            "ttft_s": round(dt, 4),
            "decode_s": 0.0,
            "elapsed_s": round(dt, 4),
            "decode_tps": 0.0,
            "e2e_tps": 0.0,
        }
    except Exception as e:
        dt = time.perf_counter() - t0
        return {
            "http_status": 0,
            "error": repr(e),
            "content": "",
            "reasoning": "",
            "tool_calls": [],
            "finish_reason": None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "tensorfold": {},
            "prefill_seconds": None,
            "ttft_s": round(dt, 4),
            "decode_s": 0.0,
            "elapsed_s": round(dt, 4),
            "decode_tps": 0.0,
            "e2e_tps": 0.0,
        }

    t_end = time.perf_counter()
    elapsed_s = max(t_end - t0, 1e-6)
    pf_s = tf.get("prefill_seconds")
    ttft_s = (t_first - t0) if t_first is not None else elapsed_s
    decode_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else elapsed_s
    comp = usage.get("completion_tokens", 0)
    prompt = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    # Guard against single-chunk buffered tool_call emission skewing decode_s
    if comp > 32 and stream_token_chunks <= 2 and decode_s < 0.05:
        if pf_s is not None and elapsed_s > float(pf_s) + 1e-3:
            eff_decode_s = elapsed_s - float(pf_s)
        else:
            eff_decode_s = elapsed_s
        decode_tps = comp / max(eff_decode_s, 1e-6)
    else:
        decode_tps = ((comp - 1) / decode_s) if comp > 1 else (comp / elapsed_s)
    e2e_tps = comp / elapsed_s
    tool_calls = [tc_by_index[i] for i in sorted(tc_by_index)]

    return {
        "http_status": status,
        "error": None,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": comp,
        "stream_token_chunks": stream_token_chunks,
        "tensorfold": tf,
        "prefill_seconds": round(float(pf_s), 4) if pf_s is not None else None,
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "elapsed_s": round(elapsed_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
    }


def _parse_meminfo_kb(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            out[key.strip()] = int(parts[0])
    return out


def read_local_mem_avail() -> dict:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return {"avail_gib": None, "avail_mib": None, "total_gib": None, "error": "/proc/meminfo unavailable"}
    try:
        vals = _parse_meminfo_kb(meminfo.read_text(encoding="utf-8", errors="replace"))
        avail_kb = vals.get("MemAvailable")
        total_kb = vals.get("MemTotal")
        if avail_kb is None:
            return {"avail_gib": None, "avail_mib": None, "total_gib": None, "error": "MemAvailable missing"}
        return {
            "avail_gib": round(avail_kb / 1048576.0, 2),
            "avail_mib": round(avail_kb / 1024.0, 1),
            "total_gib": round(total_kb / 1048576.0, 2) if total_kb is not None else None,
            "error": None,
        }
    except Exception as e:
        return {"avail_gib": None, "avail_mib": None, "total_gib": None, "error": repr(e)}


def read_worker_mem_avail(worker: str, ssh_timeout: int = 4) -> dict:
    if not worker:
        return {"avail_gib": None, "avail_mib": None, "total_gib": None, "error": "worker disabled"}
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={ssh_timeout}",
        worker,
        "grep -E '^(MemTotal|MemAvailable):' /proc/meminfo",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=ssh_timeout + 3)
        if proc.returncode != 0:
            return {
                "avail_gib": None,
                "avail_mib": None,
                "total_gib": None,
                "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:160],
            }
        vals = _parse_meminfo_kb(proc.stdout)
        avail_kb = vals.get("MemAvailable")
        total_kb = vals.get("MemTotal")
        if avail_kb is None:
            return {"avail_gib": None, "avail_mib": None, "total_gib": None, "error": "MemAvailable missing"}
        return {
            "avail_gib": round(avail_kb / 1048576.0, 2),
            "avail_mib": round(avail_kb / 1024.0, 1),
            "total_gib": round(total_kb / 1048576.0, 2) if total_kb is not None else None,
            "error": None,
        }
    except Exception as e:
        return {"avail_gib": None, "avail_mib": None, "total_gib": None, "error": repr(e)}


def snapshot_cluster_mem(worker: str) -> dict:
    return {
        "head": read_local_mem_avail(),
        "worker": read_worker_mem_avail(worker),
    }


def _parse_tool_calls(tool_calls: list[dict]) -> tuple[list[dict], list[str]]:
    parsed: list[dict] = []
    errors: list[str] = []
    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args_obj = raw_args
        elif isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception as e:
                errors.append(f"call[{idx}] ({name}) invalid JSON args: {e}")
                continue
            if not isinstance(args_obj, dict):
                errors.append(f"call[{idx}] ({name}) JSON args is not an object")
                continue
        else:
            errors.append(f"call[{idx}] ({name}) missing arguments")
            continue
        parsed.append({"name": name, "arguments": args_obj})
    return parsed, errors


def check_329_auto_grammar(endpoint: str, model: str, timeout: int, api_key: str) -> dict:
    """#329: TOOL_GRAMMAR=1 auto mode with strict + non-strict tools and pure prose."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_service_status",
                "description": "Query the live status of a production service in a given region.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string", "description": "Service name"},
                        "region": {
                            "type": "string",
                            "enum": ["us-east", "eu-west", "ap-tokyo"],
                        },
                    },
                    "required": ["service", "region"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "log_audit_note",
                "description": "Append a free-form operator audit note.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {"type": "string"},
                        "severity": {"type": "string"},
                    },
                    "required": ["message"],
                },
            },
        },
    ]

    # 1a-1: strict tool call (whole response, tool_choice="auto")
    r_strict = post_chat(
        endpoint,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Check the live status of the 'billing-api' service in region 'eu-west' using the appropriate tool.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 512,
            "reasoning_effort": "none",
            "seed": 3291,
        },
        timeout=timeout,
        api_key=api_key,
    )
    parsed_s, errs_s = _parse_tool_calls(r_strict["tool_calls"])
    leaks_s = find_dsml_leaks(r_strict["content"])
    strict_call = next((c for c in parsed_s if c["name"] == "get_service_status"), None)
    strict_ok = (
        r_strict["http_status"] == 200
        and len(errs_s) == 0
        and strict_call is not None
        and strict_call["arguments"].get("service") == "billing-api"
        and strict_call["arguments"].get("region") == "eu-west"
        and set(strict_call["arguments"].keys()) == {"service", "region"}
        and len(leaks_s) == 0
    )

    # 1a-2: non-strict tool call (SSE streaming, tool_choice="auto")
    r_nonstrict = post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Record an audit note with message 'patch-0160-verified' and severity 'info' using log_audit_note.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 512,
            "reasoning_effort": "none",
            "seed": 3292,
        },
        timeout=timeout,
        api_key=api_key,
    )
    parsed_ns, errs_ns = _parse_tool_calls(r_nonstrict["tool_calls"])
    leaks_ns = find_dsml_leaks(r_nonstrict["content"])
    ns_call = next((c for c in parsed_ns if c["name"] == "log_audit_note"), None)
    nonstrict_ok = (
        r_nonstrict["http_status"] == 200
        and len(errs_ns) == 0
        and ns_call is not None
        and isinstance(ns_call["arguments"].get("message"), str)
        and "patch-0160-verified" in ns_call["arguments"]["message"]
        and len(leaks_ns) == 0
    )

    # 1a-3: auto tool call with thinking enabled (verifies </think> -> DSML auto grammar handoff)
    r_think = post_chat(
        endpoint,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "We got an alert on 'auth-gateway' in 'ap-tokyo'. Check its status right away.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 1536,
            "reasoning_effort": "low",
            "thinking_budget": 768,
            "seed": 3293,
        },
        timeout=timeout,
        api_key=api_key,
    )
    parsed_t, errs_t = _parse_tool_calls(r_think["tool_calls"])
    leaks_t = find_dsml_leaks(r_think["content"])
    think_call = next((c for c in parsed_t if c["name"] == "get_service_status"), None)
    think_ok = (
        r_think["http_status"] == 200
        and len(errs_t) == 0
        and think_call is not None
        and think_call["arguments"].get("service") == "auth-gateway"
        and think_call["arguments"].get("region") == "ap-tokyo"
        and len(leaks_t) == 0
    )

    # 1b: pure prose question with tools offered under tool_choice="auto"
    r_prose = post_chat(
        endpoint,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "In two concise sentences, explain the difference between TCP and UDP.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "none",
            "seed": 3294,
        },
        timeout=timeout,
        api_key=api_key,
    )
    leaks_p = find_dsml_leaks(r_prose["content"])
    prose_ok = (
        r_prose["http_status"] == 200
        and len(r_prose["content"].strip()) >= 30
        and len(r_prose["tool_calls"]) == 0
        and r_prose["finish_reason"] != "tool_calls"
        and len(leaks_p) == 0
    )

    passed = strict_ok and nonstrict_ok and think_ok and prose_ok
    return {
        "pass": passed,
        "strict_whole": {
            "pass": strict_ok,
            "http_status": r_strict["http_status"],
            "finish_reason": r_strict["finish_reason"],
            "calls": parsed_s,
            "parse_errors": errs_s,
            "dsml_leaks": leaks_s,
            "content_preview": r_strict["content"][:160],
            "error": r_strict["error"],
        },
        "nonstrict_stream": {
            "pass": nonstrict_ok,
            "http_status": r_nonstrict["http_status"],
            "finish_reason": r_nonstrict["finish_reason"],
            "calls": parsed_ns,
            "parse_errors": errs_ns,
            "dsml_leaks": leaks_ns,
            "content_preview": r_nonstrict["content"][:160],
            "error": r_nonstrict["error"],
        },
        "strict_with_thinking": {
            "pass": think_ok,
            "http_status": r_think["http_status"],
            "finish_reason": r_think["finish_reason"],
            "reasoning_len": len(r_think["reasoning"]),
            "calls": parsed_t,
            "parse_errors": errs_t,
            "dsml_leaks": leaks_t,
            "content_preview": r_think["content"][:160],
            "error": r_think["error"],
        },
        "prose_no_tool": {
            "pass": prose_ok,
            "http_status": r_prose["http_status"],
            "finish_reason": r_prose["finish_reason"],
            "tool_calls_count": len(r_prose["tool_calls"]),
            "dsml_leaks": leaks_p,
            "content_len": len(r_prose["content"].strip()),
            "content_preview": r_prose["content"].strip()[:180],
            "error": r_prose["error"],
        },
    }


def check_336_tool_choice_none(endpoint: str, model: str, timeout: int, api_key: str) -> dict:
    """#336: Multi-turn coding-review with tools=[bash, read_file] and tool_choice='none' across 5 seeds x 2 modes."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command in the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a source file from the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior systems engineer doing a thorough code review. "
                "Investigate flaky tests using the available tools and provide concrete fixes."
            ),
        },
        {
            "role": "user",
            "content": "Review the recent changes in src/cache.py and diagnose why tests/test_cache.py is flaky.",
        },
        {
            "role": "assistant",
            "content": "Let me inspect git diff and read src/cache.py first.",
            "tool_calls": [
                {
                    "id": "call_review_1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": "git status --short && git diff --stat"}),
                    },
                },
                {
                    "id": "call_review_2",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "src/cache.py"}),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_review_1",
            "content": (
                " M src/cache.py\n"
                " M tests/test_cache.py\n"
                " src/cache.py        | 18 +++++++++++-------\n"
                " tests/test_cache.py |  9 ++++++---\n"
            ),
        },
        {
            "role": "tool",
            "tool_call_id": "call_review_2",
            "content": (
                "import time\n"
                "class SimpleTTLCache:\n"
                "    def __init__(self, max_items=128):\n"
                "        self._store = {}\n"
                "        self._max_items = max_items\n"
                "    def put(self, key, val, ttl_s):\n"
                "        if len(self._store) >= self._max_items:\n"
                "            for k, (_, exp) in self._store.items():\n"
                "                if exp < time.time():\n"
                "                    del self._store[k]\n"
                "        self._store[key] = (val, time.time() + ttl_s)\n"
                "    def get(self, key):\n"
                "        item = self._store.get(key)\n"
                "        if not item:\n"
                "            return None\n"
                "        val, exp = item\n"
                "        if exp < time.time():\n"
                "            del self._store[key]\n"
                "            return None\n"
                "        return val\n"
            ),
        },
        {
            "role": "assistant",
            "content": "I spotted wall-clock time.time() and mutation during dict iteration. Running pytest now.",
            "tool_calls": [
                {
                    "id": "call_review_3",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"command": "pytest -q tests/test_cache.py"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_review_3",
            "content": (
                "..FF\n"
                "FAILED tests/test_cache.py::test_evict_under_load - RuntimeError: dictionary changed size during iteration\n"
                "FAILED tests/test_cache.py::test_ttl_boundary - AssertionError: expected None at exact expiry\n"
                "2 failed, 2 passed in 0.37s\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Check tests/test_cache.py or re-run bash if you need anything else, and give me your "
                "complete code review summary with the exact root causes and concrete fixes."
            ),
        },
    ]

    seeds = [101, 202, 303, 404, 505]
    modes = [
        {
            "name": "thinking_enabled",
            "extra": {"reasoning_effort": "low", "thinking_budget": 1024, "max_tokens": 2560},
        },
        {
            "name": "thinking_none",
            "extra": {"reasoning_effort": "none", "max_tokens": 512},
        },
    ]

    runs: list[dict] = []
    empty_replies = 0
    total_tool_calls = 0
    total_dsml_leaks = 0
    http_errors = 0

    for mode in modes:
        for seed in seeds:
            payload = {
                "model": model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "none",
                "temperature": 0.7,
                "top_p": 0.95,
                "seed": seed,
                **mode["extra"],
            }
            r = post_chat(endpoint, payload, timeout=timeout, api_key=api_key)
            content_stripped = r["content"].strip()
            leaks = find_dsml_leaks(r["content"])
            is_empty = len(content_stripped) == 0
            n_tc = len(r["tool_calls"])
            if r["http_status"] != 200:
                http_errors += 1
            if is_empty:
                empty_replies += 1
            total_tool_calls += n_tc
            total_dsml_leaks += len(leaks)
            run_ok = (
                r["http_status"] == 200
                and not is_empty
                and n_tc == 0
                and len(leaks) == 0
            )
            runs.append(
                {
                    "mode": mode["name"],
                    "seed": seed,
                    "pass": run_ok,
                    "http_status": r["http_status"],
                    "finish_reason": r["finish_reason"],
                    "content_len": len(content_stripped),
                    "reasoning_len": len(r["reasoning"]),
                    "tool_calls_count": n_tc,
                    "dsml_leaks": leaks,
                    "elapsed_s": r["elapsed_s"],
                    "content_preview": content_stripped[:120],
                    "error": r["error"],
                }
            )

    passed = (
        http_errors == 0
        and empty_replies == 0
        and total_tool_calls == 0
        and total_dsml_leaks == 0
        and len(runs) == len(seeds) * len(modes)
    )
    return {
        "pass": passed,
        "total_runs": len(runs),
        "passed_runs": sum(1 for x in runs if x["pass"]),
        "http_errors": http_errors,
        "empty_replies": empty_replies,
        "total_tool_calls": total_tool_calls,
        "total_dsml_leaks": total_dsml_leaks,
        "runs": runs,
    }


def check_345_schema_lengths_and_format(endpoint: str, model: str, timeout: int, api_key: str) -> dict:
    """#345: strict: true tool with minLength=8, maxLength=24, custom format='uuid-like'."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "register_trace_token",
                "description": "Register a trace token identifier with an audit label.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "trace_id": {
                            "type": "string",
                            "minLength": 8,
                            "maxLength": 24,
                            "format": "uuid-like",
                            "description": "UUID-like trace token between 8 and 24 characters.",
                        },
                        "label": {
                            "type": "string",
                            "minLength": 3,
                            "maxLength": 24,
                        },
                    },
                    "required": ["trace_id", "label"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    sub_results: dict[str, dict] = {}
    for tc_mode in ("required", "auto"):
        r = post_chat(
            endpoint,
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Call register_trace_token with trace_id 'a1b2c3d4-9f0e' "
                            "and label 'verify-345'."
                        ),
                    }
                ],
                "tools": tools,
                "tool_choice": tc_mode,
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning_effort": "none",
                "seed": 345,
            },
            timeout=timeout,
            api_key=api_key,
        )
        parsed, errs = _parse_tool_calls(r["tool_calls"])
        leaks = find_dsml_leaks(r["content"])
        call = next((c for c in parsed if c["name"] == "register_trace_token"), None)
        trace_id = call["arguments"].get("trace_id") if call else None
        label = call["arguments"].get("label") if call else None
        len_ok = (
            isinstance(trace_id, str)
            and 8 <= len(trace_id) <= 24
            and isinstance(label, str)
            and 3 <= len(label) <= 24
        )
        ok = (
            r["http_status"] == 200
            and len(errs) == 0
            and call is not None
            and len_ok
            and len(leaks) == 0
        )
        sub_results[f"tool_choice_{tc_mode}"] = {
            "pass": ok,
            "http_status": r["http_status"],
            "finish_reason": r["finish_reason"],
            "calls": parsed,
            "trace_id_len": len(trace_id) if isinstance(trace_id, str) else None,
            "label_len": len(label) if isinstance(label, str) else None,
            "length_constraints_ok": len_ok,
            "parse_errors": errs,
            "dsml_leaks": leaks,
            "error": r["error"],
        }

    return {
        "pass": all(v["pass"] for v in sub_results.values()),
        **sub_results,
    }


def check_346_calib_meta_comm(calib_root: str, expect_comm: str = "roce") -> dict:
    """#346/#348 (0162): Inspect newest calib-zig-*.json and verify meta.comm == 'roce'."""
    search_roots: list[Path] = []
    for candidate in (
        calib_root,
        os.path.expanduser("~/.cache/dsv41-tensorfold"),
        os.path.expanduser("~/dsv41"),
    ):
        if not candidate:
            continue
        p = Path(candidate)
        if p.exists() and p not in search_roots:
            search_roots.append(p)

    found: list[tuple[float, Path]] = []
    seen: set[Path] = set()
    for root in search_roots:
        try:
            for path in root.rglob("calib-zig-*.json"):
                if not path.is_file():
                    continue
                rp = path.resolve()
                if rp in seen:
                    continue
                seen.add(rp)
                try:
                    found.append((path.stat().st_mtime, path))
                except OSError:
                    continue
        except OSError:
            continue

    found.sort(key=lambda item: item[0], reverse=True)
    if not found:
        return {
            "pass": False,
            "error": f"No calib-zig-*.json found under {[str(r) for r in search_roots]}",
            "searched_roots": [str(r) for r in search_roots],
        }

    recent_summary = []
    newest_data = None
    newest_path = found[0][1]
    newest_mtime = found[0][0]
    for mtime, path in found[:5]:
        entry: dict = {
            "path": str(path),
            "mtime_utc": datetime.datetime.fromtimestamp(mtime, tz=datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "comm": None,
            "meta_time": None,
            "config_id": None,
        }
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if path == newest_path:
                newest_data = data
            meta = data.get("meta") or {}
            entry["comm"] = meta.get("comm")
            entry["meta_time"] = meta.get("time")
            entry["config_id"] = (meta.get("shape") or {}).get("id")
        except Exception as e:
            entry["error"] = repr(e)
        recent_summary.append(entry)

    if newest_data is None:
        return {
            "pass": False,
            "error": f"Failed to parse newest calibration file {newest_path}",
            "recent_files": recent_summary,
        }

    meta = newest_data.get("meta") or {}
    actual_comm = meta.get("comm")
    ok = actual_comm == expect_comm
    return {
        "pass": ok,
        "expected_comm": expect_comm,
        "actual_comm": actual_comm,
        "newest_path": str(newest_path),
        "newest_mtime_utc": datetime.datetime.fromtimestamp(
            newest_mtime, tz=datetime.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": newest_data.get("engine"),
        "meta_time": meta.get("time"),
        "shape": meta.get("shape"),
        "total_calib_files": len(found),
        "recent_files": recent_summary,
    }


def build_50k_haystack(salt: str, n_repeats: int = 1380) -> tuple[str, list[tuple[str, str]]]:
    """Build ~50K-token unique haystack with 3 embedded needles at 12%, 51%, 89% depth."""
    needles_spec = [
        (0.12, "ALPHA_CODE", f"COBALT-{salt}-4821"),
        (0.51, "BETA_CODE", f"QUARTZ-{salt}-9137"),
        (0.89, "GAMMA_CODE", f"AMBER-{salt}-2604"),
    ]
    blocks = []
    for i in range(n_repeats):
        s = HAYSTACK_SENTENCES[i % len(HAYSTACK_SENTENCES)]
        chk = ((i * 2654435761) ^ 0x5A3C) & 0xFFFF
        blocks.append(f"[DOC-{salt}-{i:05d}] {s} Metric checksum={chk:04x}.")
    for frac, key, val in reversed(needles_spec):
        idx = int(len(blocks) * frac)
        blocks.insert(
            idx,
            f"[CLASSIFIED-RECORD-{salt}] The exact verified {key} is {val}. Record this value verbatim.",
        )
    return "\n".join(blocks), [(k, v) for _, k, v in needles_spec]


def run_speed_and_memory_snapshot(
    endpoint: str,
    model: str,
    timeout: int,
    api_key: str,
    worker: str,
    prefill_repeats: int = 1380,
) -> dict:
    """Quick Speed & Memory Snapshot (5a greedy prose, 5b fresh code, 5c #338 JsonCopy, 5d ~50K prefill + mem)."""
    # Warmup + probe whether SSE stream includes tensorfold.prefill_seconds
    warm_sse = post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Count from 1 to 20 separated by spaces."}],
            "temperature": 0.0,
            "max_tokens": 48,
            "reasoning_effort": "none",
            "seed": 1,
        },
        timeout=timeout,
        api_key=api_key,
    )
    sse_has_pf = warm_sse["prefill_seconds"] is not None
    nonstream_has_pf = False
    if not sse_has_pf:
        warm_ns = post_chat(
            endpoint,
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "temperature": 0.0,
                "max_tokens": 8,
                "reasoning_effort": "none",
                "seed": 2,
            },
            timeout=timeout,
            api_key=api_key,
        )
        nonstream_has_pf = warm_ns["prefill_seconds"] is not None

    # 5a) Warm greedy prose (T=0, 256 tok)
    r_prose = post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explain in detail how B-trees, LSM-trees, and write-ahead logs interact in modern "
                        "storage engines, covering compaction tradeoffs, bloom filters, and crash recovery."
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "none",
            "seed": 42,
        },
        timeout=timeout,
        api_key=api_key,
    )
    prose_ok = r_prose["http_status"] == 200 and r_prose["completion_tokens"] > 0 and r_prose["decode_tps"] > 0
    res_prose = {
        "pass": prose_ok,
        "http_status": r_prose["http_status"],
        "prompt_tokens": r_prose["prompt_tokens"],
        "completion_tokens": r_prose["completion_tokens"],
        "ttft_s": r_prose["ttft_s"],
        "decode_s": r_prose["decode_s"],
        "elapsed_s": r_prose["elapsed_s"],
        "decode_tps": r_prose["decode_tps"],
        "e2e_tps": r_prose["e2e_tps"],
        "error": r_prose["error"],
    }

    # 5b) Warm fresh code (T=0, 384 tok)
    r_code = post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a complete, production-quality Python implementation of an async token-bucket "
                        "and sliding-window rate limiter with per-key state, TTL eviction, metrics counters, "
                        "and asyncio.Lock safety. Output code only."
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 384,
            "reasoning_effort": "none",
            "seed": 42,
        },
        timeout=timeout,
        api_key=api_key,
    )
    code_ok = r_code["http_status"] == 200 and r_code["completion_tokens"] > 0 and r_code["decode_tps"] > 0
    res_code = {
        "pass": code_ok,
        "http_status": r_code["http_status"],
        "prompt_tokens": r_code["prompt_tokens"],
        "completion_tokens": r_code["completion_tokens"],
        "ttft_s": r_code["ttft_s"],
        "decode_s": r_code["decode_s"],
        "elapsed_s": r_code["elapsed_s"],
        "decode_tps": r_code["decode_tps"],
        "e2e_tps": r_code["e2e_tps"],
        "error": r_code["error"],
    }

    # 5c) #338 JsonCopy: write_file copying a 128-line code block from user message
    source_lines = JSONCOPY_CODE.splitlines()
    write_file_tool = {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write exact file contents to disk at the specified path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path"},
                    "content": {"type": "string", "description": "Complete file contents to write"},
                },
                "required": ["path", "content"],
            },
        },
    }
    r_jc = post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Save the exact Python module below verbatim to path 'src/sharded_cache.py' by calling "
                        "the write_file tool. Do not omit, summarize, or alter any line. Output no extra prose.\n\n"
                        f"```python\n{JSONCOPY_CODE}\n```"
                    ),
                }
            ],
            "tools": [write_file_tool],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 2560,
            "reasoning_effort": "none",
            "seed": 338,
        },
        timeout=timeout,
        api_key=api_key,
    )
    jc_parsed, jc_errs = _parse_tool_calls(r_jc["tool_calls"])
    jc_leaks = find_dsml_leaks(r_jc["content"])
    wf_call = next((c for c in jc_parsed if c["name"] == "write_file"), None)
    written_path = wf_call["arguments"].get("path") if wf_call else None
    written_content = wf_call["arguments"].get("content") if wf_call else ""
    written_lines = written_content.splitlines() if isinstance(written_content, str) else []
    src_nonempty = [ln.strip() for ln in source_lines if ln.strip()]
    written_set = {ln.strip() for ln in written_lines if ln.strip()}
    matched_lines = sum(1 for ln in src_nonempty if ln in written_set)
    line_match_ratio = round(matched_lines / max(len(src_nonempty), 1), 4)
    exact_match = isinstance(written_content, str) and written_content.strip() == JSONCOPY_CODE.strip()
    jc_ok = (
        r_jc["http_status"] == 200
        and len(jc_errs) == 0
        and wf_call is not None
        and written_path == "src/sharded_cache.py"
        and line_match_ratio >= 0.90
        and r_jc["decode_tps"] > 0
        and len(jc_leaks) == 0
    )
    res_jc = {
        "pass": jc_ok,
        "http_status": r_jc["http_status"],
        "prompt_tokens": r_jc["prompt_tokens"],
        "completion_tokens": r_jc["completion_tokens"],
        "ttft_s": r_jc["ttft_s"],
        "decode_s": r_jc["decode_s"],
        "elapsed_s": r_jc["elapsed_s"],
        "decode_tps": r_jc["decode_tps"],
        "e2e_tps": r_jc["e2e_tps"],
        "path": written_path,
        "source_lines": len(source_lines),
        "written_lines": len(written_lines),
        "exact_match": exact_match,
        "line_match_ratio": line_match_ratio,
        "parse_errors": jc_errs,
        "dsml_leaks": jc_leaks,
        "error": r_jc["error"],
    }

    # 5d) ~50K-token cold prefill + warm prompt_memo repeat + MemAvailable before/during/after
    salt = f"v{int(time.time()) % 100000}"
    hay, needles = build_50k_haystack(salt, n_repeats=prefill_repeats)
    q_cold = (
        "\n\nList the exact values for ALPHA_CODE, BETA_CODE, GAMMA_CODE from the "
        "CLASSIFIED-RECORD lines above. Reply concisely with ONLY the three key=value pairs."
    )
    msgs_cold = [{"role": "user", "content": hay + q_cold}]

    mem_before = snapshot_cluster_mem(worker)

    # Background memory sampler during cold 50K prefill
    stop_evt = threading.Event()
    during_samples: list[dict] = []
    t_sample_start = time.perf_counter()

    def _poll_mem() -> None:
        # Small initial delay so prefill is actively allocating/running
        if stop_evt.wait(0.8):
            return
        while not stop_evt.is_set():
            snap = snapshot_cluster_mem(worker)
            during_samples.append(
                {
                    "t_s": round(time.perf_counter() - t_sample_start, 2),
                    "head_avail_gib": snap["head"]["avail_gib"],
                    "worker_avail_gib": snap["worker"]["avail_gib"],
                }
            )
            if stop_evt.wait(1.5):
                break

    sampler_thread = threading.Thread(target=_poll_mem, daemon=True)
    sampler_thread.start()
    try:
        cold_payload = {
            "model": model,
            "messages": msgs_cold,
            "temperature": 0.0,
            "max_tokens": 96,
            "reasoning_effort": "none",
            "seed": 5001,
        }
        if sse_has_pf or not nonstream_has_pf:
            r_cold = post_chat_stream(endpoint, cold_payload, timeout=max(timeout, 300), api_key=api_key)
            cold_mode = "stream"
        else:
            r_cold = post_chat(endpoint, cold_payload, timeout=max(timeout, 300), api_key=api_key)
            r_cold["ttft_s"] = r_cold["prefill_seconds"] if r_cold["prefill_seconds"] is not None else r_cold["elapsed_s"]
            cold_mode = "non_stream_for_prefill_seconds"
    finally:
        stop_evt.set()
        sampler_thread.join(timeout=6.0)

    mem_after_cold = snapshot_cluster_mem(worker)

    head_during_vals = [s["head_avail_gib"] for s in during_samples if s["head_avail_gib"] is not None]
    worker_during_vals = [s["worker_avail_gib"] for s in during_samples if s["worker_avail_gib"] is not None]
    mem_during = {
        "sample_count": len(during_samples),
        "head_min_avail_gib": min(head_during_vals) if head_during_vals else None,
        "worker_min_avail_gib": min(worker_during_vals) if worker_during_vals else None,
        "samples": during_samples,
    }

    cold_found = sum(1 for _, v in needles if v in r_cold["content"])
    cold_pf_denom = r_cold["prefill_seconds"] or r_cold["ttft_s"] or r_cold["elapsed_s"]
    cold_pf_tps = round(r_cold["prompt_tokens"] / cold_pf_denom, 1) if cold_pf_denom and cold_pf_denom > 0 else 0.0
    cold_ok = (
        r_cold["http_status"] == 200
        and r_cold["prompt_tokens"] >= 45000
        and cold_found == len(needles)
    )

    # Warm prompt_memo repeat on the exact same 50K prefix
    msgs_warm = msgs_cold + [
        {"role": "assistant", "content": r_cold["content"]},
        {"role": "user", "content": "Repeat ONLY the GAMMA_CODE value verbatim."},
    ]
    warm_payload = {
        "model": model,
        "messages": msgs_warm,
        "temperature": 0.0,
        "max_tokens": 32,
        "reasoning_effort": "none",
        "seed": 5002,
    }
    r_warm_stream = post_chat_stream(endpoint, warm_payload, timeout=timeout, api_key=api_key)
    warm_pf_s = r_warm_stream["prefill_seconds"]
    warm_ns_elapsed = None
    if warm_pf_s is None and nonstream_has_pf:
        # Take a second ~0.4s warm non-streaming hit purely to capture exact server tensorfold.prefill_seconds
        r_warm_ns = post_chat(endpoint, warm_payload, timeout=timeout, api_key=api_key)
        warm_pf_s = r_warm_ns["prefill_seconds"]
        warm_ns_elapsed = r_warm_ns["elapsed_s"]

    mem_after_warm = snapshot_cluster_mem(worker)

    gamma_val = needles[-1][1]
    warm_needle_ok = gamma_val in r_warm_stream["content"]
    warm_cache_pct = round(
        100.0 * r_warm_stream["cached_tokens"] / max(r_warm_stream["prompt_tokens"], 1), 2
    )
    warm_ok = (
        r_warm_stream["http_status"] == 200
        and r_warm_stream["cached_tokens"] > 0
        and warm_needle_ok
    )

    res_50k = {
        "pass": cold_ok and warm_ok,
        "telemetry_probe": {
            "sse_has_prefill_seconds": sse_has_pf,
            "nonstream_has_prefill_seconds": nonstream_has_pf,
            "cold_request_mode": cold_mode,
        },
        "cold": {
            "pass": cold_ok,
            "http_status": r_cold["http_status"],
            "prompt_tokens": r_cold["prompt_tokens"],
            "cached_tokens": r_cold["cached_tokens"],
            "completion_tokens": r_cold["completion_tokens"],
            "ttft_s": r_cold["ttft_s"],
            "prefill_seconds": r_cold["prefill_seconds"],
            "elapsed_s": r_cold["elapsed_s"],
            "prefill_tok_s": cold_pf_tps,
            "needles_found": cold_found,
            "needles_total": len(needles),
            "reply": r_cold["content"].strip()[:160],
            "error": r_cold["error"],
        },
        "warm_prompt_memo": {
            "pass": warm_ok,
            "http_status": r_warm_stream["http_status"],
            "prompt_tokens": r_warm_stream["prompt_tokens"],
            "cached_tokens": r_warm_stream["cached_tokens"],
            "cache_hit_pct": warm_cache_pct,
            "completion_tokens": r_warm_stream["completion_tokens"],
            "ttft_s": r_warm_stream["ttft_s"],
            "prefill_seconds": warm_pf_s,
            "elapsed_s": r_warm_stream["elapsed_s"],
            "nonstream_probe_elapsed_s": warm_ns_elapsed,
            "needle_ok": warm_needle_ok,
            "reply": r_warm_stream["content"].strip()[:100],
            "error": r_warm_stream["error"],
        },
        "memory_available": {
            "before_cold": mem_before,
            "during_cold": mem_during,
            "after_cold": mem_after_cold,
            "after_warm": mem_after_warm,
        },
    }

    return {
        "pass": prose_ok and code_ok and jc_ok and res_50k["pass"],
        "greedy_prose_t0_256": res_prose,
        "fresh_code_t0_384": res_code,
        "jsoncopy_338_write_file": res_jc,
        "prefill_50k_and_memory": res_50k,
    }


def _fmt_gib(val: float | None) -> str:
    return f"{val:.2f} GiB" if val is not None else "n/a"


def print_summary(report: dict) -> None:
    print("\n================ LIVE VERIFICATION SUMMARY (v1.6.1+ / 0160-0165) ================")
    print(f"Host: {report['host']} | Endpoint: {report['endpoint']} | Model: {report['model']}")

    c329 = report["checks"]["issue_329_auto_grammar"]
    print(
        f"[{'PASS' if c329['pass'] else 'FAIL'}] #329 TOOL_GRAMMAR=1 auto mode: "
        f"strict={c329['strict_whole']['pass']} stream_nonstrict={c329['nonstrict_stream']['pass']} "
        f"think={c329['strict_with_thinking']['pass']} prose={c329['prose_no_tool']['pass']}"
    )

    c336 = report["checks"]["issue_336_tool_choice_none"]
    print(
        f"[{'PASS' if c336['pass'] else 'FAIL'}] #336 TOOL_NONE_GRAMMAR=1 + stripSuppressed: "
        f"{c336['passed_runs']}/{c336['total_runs']} ok | empty={c336['empty_replies']} "
        f"tool_calls={c336['total_tool_calls']} dsml_leaks={c336['total_dsml_leaks']}"
    )

    c345 = report["checks"]["issue_345_schema_lengths_format"]
    r_req = c345["tool_choice_required"]
    r_aut = c345["tool_choice_auto"]
    print(
        f"[{'PASS' if c345['pass'] else 'FAIL'}] #345 minLength/maxLength + custom format: "
        f"required(HTTP {r_req['http_status']}, ok={r_req['pass']}) "
        f"auto(HTTP {r_aut['http_status']}, ok={r_aut['pass']})"
    )

    c346 = report["checks"]["issue_346_calib_meta_comm"]
    print(
        f"[{'PASS' if c346['pass'] else 'FAIL'}] #346/#348 calib meta.comm: "
        f"actual={c346.get('actual_comm')!r} expected={c346.get('expected_comm')!r} "
        f"file={c346.get('newest_path', c346.get('error'))}"
    )

    spd = report["checks"]["speed_and_memory"]
    gp = spd["greedy_prose_t0_256"]
    fc = spd["fresh_code_t0_384"]
    jc = spd["jsoncopy_338_write_file"]
    p50 = spd["prefill_50k_and_memory"]
    cold = p50["cold"]
    warm = p50["warm_prompt_memo"]
    mem = p50["memory_available"]
    print(f"[{'PASS' if spd['pass'] else 'FAIL'}] Speed & Memory Snapshot:")
    print(
        f"  - Greedy prose (T=0, 256 tok):  {gp['decode_tps']} tok/s "
        f"({gp['completion_tokens']} tok, ttft={gp['ttft_s']}s)"
    )
    print(
        f"  - Fresh code   (T=0, 384 tok):  {fc['decode_tps']} tok/s "
        f"({fc['completion_tokens']} tok, ttft={fc['ttft_s']}s)"
    )
    print(
        f"  - #338 JsonCopy write_file:     {jc['decode_tps']} tok/s "
        f"(e2e={jc['e2e_tps']} tok/s, {jc['completion_tokens']} tok, lines={jc['written_lines']}/{jc['source_lines']}, "
        f"match={jc['line_match_ratio']:.1%}, exact={jc['exact_match']})"
    )
    print(
        f"  - ~50K cold prefill:            {cold['prefill_tok_s']} tok/s "
        f"({cold['prompt_tokens']} tok, ttft={cold['ttft_s']}s, "
        f"prefill_s={cold['prefill_seconds']}s, needles={cold['needles_found']}/{cold['needles_total']})"
    )
    print(
        f"  - ~50K warm prompt_memo:        ttft={warm['ttft_s']}s, prefill_s={warm['prefill_seconds']}s, "
        f"cached={warm['cached_tokens']}/{warm['prompt_tokens']} ({warm['cache_hit_pct']}%), "
        f"needle_ok={warm['needle_ok']}"
    )
    print(
        "  - MemAvailable head:            "
        f"before={_fmt_gib(mem['before_cold']['head']['avail_gib'])} | "
        f"during_min={_fmt_gib(mem['during_cold']['head_min_avail_gib'])} | "
        f"after_cold={_fmt_gib(mem['after_cold']['head']['avail_gib'])} | "
        f"after_warm={_fmt_gib(mem['after_warm']['head']['avail_gib'])}"
    )
    print(
        "  - MemAvailable worker:          "
        f"before={_fmt_gib(mem['before_cold']['worker']['avail_gib'])} | "
        f"during_min={_fmt_gib(mem['during_cold']['worker_min_avail_gib'])} | "
        f"after_cold={_fmt_gib(mem['after_cold']['worker']['avail_gib'])} | "
        f"after_warm={_fmt_gib(mem['after_warm']['worker']['avail_gib'])}"
    )
    overall = "PASS" if report["all_pass"] else "FAIL"
    print(f"================ OVERALL VERDICT: {overall} ================\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-url",
        default="http://127.0.0.1:8888/v1",
        help="OpenAI-compatible base URL (default: http://127.0.0.1:8888/v1)",
    )
    ap.add_argument(
        "--model",
        default="DeepSeek-V4.1-Flash-1214",
        help="Served model name (default: DeepSeek-V4.1-Flash-1214)",
    )
    ap.add_argument(
        "--calib-root",
        default=os.path.expanduser("~/.cache/dsv41-tensorfold"),
        help="Root directory containing calib-zig-*.json files (default: ~/.cache/dsv41-tensorfold)",
    )
    ap.add_argument(
        "--expect-comm",
        default="roce",
        help="Expected meta.comm value in newest calib-zig-*.json (default: roce)",
    )
    ap.add_argument(
        "--worker",
        default="",
        help="Optional worker SSH target (e.g. user@10.0.0.2) for MemAvailable snapshots; empty to skip",
    )
    ap.add_argument(
        "--prefill-repeats",
        type=int,
        default=1380,
        help="Haystack repeat count (~1380 ~= 50.5K tokens)",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="HTTP request timeout in seconds (default: 300)",
    )
    ap.add_argument(
        "--out",
        default="",
        help="Optional output path for full structured JSON report",
    )
    ap.add_argument(
        "--print-json",
        action="store_true",
        help="Also print the full structured JSON report to stdout",
    )
    args = ap.parse_args()

    endpoint = chat_completions_url(args.base_url)
    api_key = os.environ.get("OPENAI_API_KEY", "")
    t_start = time.perf_counter()

    print(f"[1/5] Running #329 TOOL_GRAMMAR=1 auto-mode checks against {endpoint} ...", flush=True)
    c329 = check_329_auto_grammar(endpoint, args.model, args.timeout, api_key)

    print("[2/5] Running #336 TOOL_NONE_GRAMMAR=1 + stripSuppressed (5 seeds x 2 modes) ...", flush=True)
    c336 = check_336_tool_choice_none(endpoint, args.model, args.timeout, api_key)

    print("[3/5] Running #345 JSON Schema minLength/maxLength + custom format checks ...", flush=True)
    c345 = check_345_schema_lengths_and_format(endpoint, args.model, args.timeout, api_key)

    print(f"[4/5] Inspecting newest calib-zig-*.json under {args.calib_root} (#346/#348) ...", flush=True)
    c346 = check_346_calib_meta_comm(args.calib_root, expect_comm=args.expect_comm)

    print("[5/5] Running Quick Speed & Memory Snapshot (prose, code, #338 JsonCopy, ~50K prefill) ...", flush=True)
    spd = run_speed_and_memory_snapshot(
        endpoint,
        args.model,
        args.timeout,
        api_key,
        worker=args.worker,
        prefill_repeats=args.prefill_repeats,
    )

    all_pass = c329["pass"] and c336["pass"] and c345["pass"] and c346["pass"] and spd["pass"]
    report = {
        "timestamp_utc": datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "endpoint": endpoint,
        "model": args.model,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "all_pass": all_pass,
        "checks": {
            "issue_329_auto_grammar": c329,
            "issue_336_tool_choice_none": c336,
            "issue_345_schema_lengths_format": c345,
            "issue_346_calib_meta_comm": c346,
            "speed_and_memory": spd,
        },
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote JSON report -> {out_path}", flush=True)

    print_summary(report)
    if args.print_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
