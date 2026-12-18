#!/usr/bin/env python3
"""Controlled C=1 Prose T=1.0 (thinking=high) + bit-exact SHA-256 verification benchmark."""
import argparse, hashlib, json, statistics, time, urllib.request

URL = "http://127.0.0.1:8888/v1/chat/completions"
MODEL = "DeepSeek-V4.1-Flash-1214"

PROMPTS = [
    ("ru_power_s101", 101, 1.0, "high", 768,
     "Подробно и живо объясни, почему в распределительных электросетях используют трёхфазный переменный ток, а не постоянный, приведи исторический контекст войны токов и объясни, где сегодня наоборот побеждает HVDC."),
    ("en_lockfree_s102", 102, 1.0, "high", 768,
     "Write a thoughtful, well-structured technical essay on why lock-free data structures are harder to get right than mutex-based ones, covering ABA, memory reclamation, and cache-line bouncing."),
    ("ru_nvme_s103", 103, 1.0, "high", 768,
     "Разбери детально архитектуру современных NVMe SSD: как работают FTL, wear leveling, SLC-кэш, TRIM и почему случайная запись на заполненном диске проседает в разы."),
    ("ru_history_s104", 104, 1.0, "high", 768,
     "Напиши развёрнутый исторический очерк о том, как изобретение книгопечатания Гутенбергом изменило экономику знаний, науку и политику в Европе XV–XVI веков."),
    ("en_story_s105", 105, 1.0, "high", 768,
     "Write a vivid, atmospheric narrative essay describing a night watch aboard an early 20th-century lighthouse during an Atlantic autumn gale, focusing on sensory detail and quiet resilience."),
    ("ru_tcp_t0_s201", 201, 0.0, "none", 512,
     "Объясни подробно, как работает протокол TCP: handshake, sliding window, congestion control (CUBIC и BBR), fast retransmit, SACK и почему возникает bufferbloat."),
]

def run_one(name, seed, temp, effort, max_tok, prompt):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tok,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c: content.append(c)
                if r: reasoning.append(r)
    total = time.perf_counter() - t0
    ttft = ttft or total
    ctok = (usage or {}).get("completion_tokens", 0)
    full = "".join(reasoning) + "\n<<<SPLIT>>>\n" + "".join(content)
    sha = hashlib.sha256(full.encode("utf-8")).hexdigest()[:16]
    dec_s = max(total - ttft, 1e-6)
    dec_tps = (ctok - 1) / dec_s if ctok > 1 else 0.0
    e2e_tps = ctok / max(total, 1e-6)
    return {
        "name": name, "seed": seed, "temp": temp, "effort": effort,
        "tokens": ctok, "ttft_s": round(ttft, 3), "total_s": round(total, 3),
        "decode_tok_s": round(dec_tps, 2), "e2e_tok_s": round(e2e_tps, 2),
        "sha16": sha, "reasoning_chars": len("".join(reasoning)), "content_chars": len("".join(content)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help="Optional reference JSON for bit-exact SHA check")
    args = ap.parse_args()
    ref_shas = {}
    if args.ref:
        ref_d = json.load(open(args.ref))
        ref_shas = {r["name"]: r["sha16"] for r in ref_d["runs"]}
    runs = []
    for p in PROMPTS:
        r = run_one(*p)
        if ref_shas:
            r["bit_exact"] = (r["sha16"] == ref_shas.get(r["name"]))
        runs.append(r)
        ex = f" exact={r['bit_exact']}" if "bit_exact" in r else ""
        print(f"  {r['name']:18s}: dec={r['decode_tok_s']:6.2f} e2e={r['e2e_tok_s']:6.2f} ttft={r['ttft_s']:.3f}s tok={r['tokens']} sha={r['sha16']}{ex}", flush=True)
    t1 = [r for r in runs if r["temp"] == 1.0]
    t0 = [r for r in runs if r["temp"] == 0.0]
    summary = {
        "label": args.label,
        "prose_t1_decode_mean": round(statistics.mean(r["decode_tok_s"] for r in t1), 2),
        "prose_t1_e2e_mean": round(statistics.mean(r["e2e_tok_s"] for r in t1), 2),
        "prose_t1_ttft_mean": round(statistics.mean(r["ttft_s"] for r in t1), 3),
        "greedy_t0_decode": t0[0]["decode_tok_s"],
        "all_bit_exact": all(r.get("bit_exact", True) for r in runs) if ref_shas else None,
        "runs": runs,
    }
    json.dump(summary, open(args.out, "w"), indent=2)
    print(f"SUMMARY [{args.label}]: prose_t1 dec={summary['prose_t1_decode_mean']} e2e={summary['prose_t1_e2e_mean']} ttft={summary['prose_t1_ttft_mean']}s | greedy_t0={summary['greedy_t0_decode']} | exact={summary['all_bit_exact']}")

if __name__ == "__main__":
    main()
