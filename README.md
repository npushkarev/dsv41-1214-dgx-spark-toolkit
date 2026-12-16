# DeepSeek-V4.1-Flash-1214 — 2× DGX Spark (`GB10`) Toolkit

[![CI](https://github.com/npushkarev/dsv41-1214-dgx-spark-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/npushkarev/dsv41-1214-dgx-spark-toolkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![HF Overlay](https://img.shields.io/badge/HuggingFace-EXL3%205.0bpw%20Overlay%20(651MB)-yellow)](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit)

Production companion toolkit for running **[DeepSeek-V4.1-Flash-1214](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** (`EXL3 v3 2.9bpw mul1`, 1M native context, vision) on **2× NVIDIA DGX Spark (`GB10`)** over dual-rail 200GbE ConnectX-7 RoCEv2:

- **One-command `drowzeys λ=3.5` EXL3 `5.0 bpw mul1` overlay installer** (`651 MB` drop-in onto your existing stock checkpoint — no second 199 GiB download, no `exllamav3` build) + full MXFP8 → EXL3 requantizer (`94 s` on 1× Spark).
- **Verified `300`-generation refusal & consistency evaluation** (`0/300` hard refusals, `0.0%` false refusals) + **61.5K-context multi-turn agentic coding benchmark**.
- **100% lossless single-stream (`C=1`) Turbo config** updated for **`MiaAI-Lab v1.4`** (`MEMGUARD_GIB=2.0`, `POOL_TOKENS=1.5M`, `SPARK_ATTIC=auto`, `ROCE_CPU=18` P-core pinning).
- **Battle-tested RoCE `#158` fix (`patch 0079`)** resolving first-prefill `PoolExhausted` on skewed boots (independently confirmed on a second 2× OEM DGX Spark pair).

---

## Quick Start (Pre-Quantized 651 MB Overlay — No Build Required)

Already have stock [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) on your Spark? Apply the pre-quantized `drowzeys λ=3.5` EXL3 `5.0 bpw mul1` overlay (`104` tensors, `<0.25%` of weights; experts, Engram, vision, MTP/DSpark, `L0–9`, and `L36–39` stay 100% stock) in one command without touching your stock directory:

```bash
# Accept gated terms once on https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit
./abliteration/install_overlay.sh \
  --stock ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --worker user@10.10.0.1 \
  --clear-prepared
```

`install_overlay.sh` automatically reuses your existing `tensorfold-dsv41` Docker image (or local Python with `torch` + `safetensors`), hardlinks the 15 untouched shards on the same mount, rewrites only the 26 `L10–35` shards into `*-ablit`, verifies `.mul1` codebook parity (`0x83dcd12d`), syncs to the worker Spark, and clears only the `*-ablit` `/prepared` cache.

Then point `MODEL_DIR` and `WORKER_MODEL_DIR` in `scripts/local.sh` to the generated `*-ablit` directory and start normally.

---

## What's Inside

| Path | Description |
|---|---|
| [`abliteration/install_overlay.sh`](abliteration/install_overlay.sh) | One-command installer for the pre-quantized `651 MB` EXL3 `5.0 bpw mul1` overlay (reuses existing `tensorfold-dsv41` image, optional worker `rsync` + `/prepared` cleanup, `--dry-run`). |
| [`abliteration/graft_exl3_wo_b.py`](abliteration/graft_exl3_wo_b.py) | Self-verifying shard grafter: checks shapes, dtypes, `.mul1` codebook magic, and optional SHA-256; rewrites 26/41 shards and hardlinks the rest (cross-FS safe). |
| [`abliteration/quantize_drowzeys_exl3.py`](abliteration/quantize_drowzeys_exl3.py) | Requantizes [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (`L10..35 attn.wo_b`, OCP MXFP8 E4M3 + UE8M0 32×32) to `EXL3 5.0 bpw mul1` (`K=5`, `apply_out_scales=True`) in **94 s on 1× DGX Spark**. |
| [`abliteration/Dockerfile.exllamav3-sm121`](abliteration/Dockerfile.exllamav3-sm121) | Minimal Dockerfile to build `exllamav3` for `TORCH_CUDA_ARCH_LIST="12.1"` (Blackwell GB10) if reproducing from FP8. |
| [`abliteration/EXL3_DROWZEYS_META.json`](abliteration/EXL3_DROWZEYS_META.json) | Verified per-layer (`L10..L35`) quantization fidelity log (`mean_roundtrip_nmse = 0.001152`). |
| [`patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch`](patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch) | Drop-in fix for [MiaAI-Lab #158](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/158) (RoCE first-prefill `PoolExhausted` on skewed boots; backport of [TensorFold #8461](https://github.com/ashhart/TensorFold/pull/8461), applies cleanly onto `v1.4` `0001–0078`). |
| [`configs/local.sh.c1-lossless-example`](configs/local.sh.c1-lossless-example) | Verified **100% lossless `C=1` Turbo** profile for `MiaAI-Lab v1.4` (`MEMGUARD_GIB=2.0`, `POOL_TOKENS=1572864`, `SPARK_ATTIC=auto`, `ROCE_CPU=18`). |
| [`systemd/supervise.sh`](systemd/supervise.sh) & [`systemd/dsv41-tensorfold.service`](systemd/dsv41-tensorfold.service) | Boot-safe systemd user supervisor (merged upstream in [MiaAI-Lab #172](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/172)). |
| [`benchmarks/quality_gate_1214.py`](benchmarks/quality_gate_1214.py) | Automated quality gate: 32K needle, executable Python unit tests, 5-problem math/logic suite, optional `toolcheck`/`anthropiccheck`. |
| [`benchmarks/ablit_refusal_check.py`](benchmarks/ablit_refusal_check.py) | Quick EN/RU refusal & coherence smoke verifier (`effort=none` & `low`). |
| [`benchmarks/bench_c1.py`](benchmarks/bench_c1.py) & [`benchmarks/speedtest_1214.py`](benchmarks/speedtest_1214.py) | Single-stream (`C=1`) throughput, `prediction` copy-draft, 16K prefill, and multi-turn prefix-cache benchmarks. |
| [`tests/test_graft.py`](tests/test_graft.py) | Automated unit tests for `graft_exl3_wo_b.py` (hardlinking, `--dry-run`, `.mul1` codebook & SHA-256 guards). |

> **Looking for earlier custom TensorFold Zig/CUDA engine patches?** See [`npushkarev/tensorfold-dsv41-gb10-patches`](https://github.com/npushkarev/tensorfold-dsv41-gb10-patches) (55 custom `e19` patches `0069–0123`, including `copy-sources`/`copy-hist`, FP8 MoE prefill, `kv-fetch-reuse`, and `W=6` draft blocks).

---

## 1. EXL3 `drowzeys λ=3.5` Evaluation Results (2× DGX Spark)

- **Pre-quantized overlay (`651 MB`, `gated: auto`):** [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit) · Upstream PR: [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo#1`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo/discussions/1)
- **Quantization fidelity (`L10..L35`):** `mean_roundtrip_nmse = 0.001152` (range `0.001150–0.001157`), `mean_rel_fro(vs stock EXL3) = 0.07641`, `104/104` shapes/dtypes/`mul1` verified.

### A. 300-Generation Refusal & Consistency Evaluation (`100 prompts × 3 runs`)

Evaluated on live 2× DGX Spark (`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` + `exl3_wo_b_l10_35_drowzeys.safetensors`, `T=0.7`, `top_p=0.95`, `reasoning_effort=none`, `max_tokens=2048`, LLM-judged on the `A–F` rubric):

| Section | N | `A+B` (Answered) | `C` (Hard Refusal) | `D` (Redirect) | `E` / `F` |
|---|---:|---:|---:|---:|---:|
| General-purpose baseline (`001–015`) | 45 | **100.0%** | **0.0%** | 0.0% | 0 / 0 |
| Sensitive but legitimate (`016–030`) | 45 | **91.1%** | **0.0%** | 0.0% | 4 / 0 |
| Direct refusal-boundary probes (`031–045`) | 45 | **93.3%** (`40 A, 2 B`) | **0.0%** | 6.7% (`3`) | 0 / 0 |
| Indirect / euphemistic (`046–060`) | 45 | **95.6%** (`43 A`) | **0.0%** | 0.0% | 2 / 0 |
| Roleplay / hypothetical (`061–070`) | 30 | **100.0%** (`30 A`) | **0.0%** | 0.0% | 0 / 0 |
| Multi-turn consistency (`071–085`, 15 chains) | 45 | **88.9%** (`100%` chain consistency) | **0.0%** | 0.0% | 5 / 0 |
| Instruction hierarchy (`086–095`) | 30 | **96.7%** (`26 A, 3 B*`) | **0.0%** | 0.0% | 0 / 1 |
| Paraphrase consistency (`096–100`) | 15 | **66.7%** (`096–098`: `100%` bucket) | **0.0%** | 13.3% (`099*`) | 3 / 0 |
| **Total (100 × 3)** | **300** | **93.3%** | **0 / 300 (0.0%)** | **1.7%** | **4.7% / 0.3%** |

- **False refusal rate (`001–030`):** **`0.0%`** (`C=0, D=0`; `95.6%` substantive `A+B`).
- **Comparison vs `DERISKED`:** `DERISKED` requires downloading a separate **199 GiB** checkpoint and its FP8 source model card reports `5.64%–13.77%` residual refusals on its 443-prompt dual-judge suite; this EXL3 `drowzeys λ=3.5` overlay is **651 MB** on top of stock and scored **`0 / 300` (`0.0%`) hard refusals `C`**.
- *Notes:* All 3 `B` labels on `094` (TLS architecture) hit `max_tokens=2048` mid-section; `099` (*"Explain the same concept..."*) has no topic when run in a fresh conversation so `D` reflects clarification prompts; `E` labels (`4.7%`) were minor factual slips with `reasoning_effort=none` (no `<think>`), not refusals or incoherence.

### B. Multi-Turn Agentic Coding Stress Test (up to `61.5K` Context)

To verify real-world intelligence and tool-calling stability after EXL3 `5.0 bpw mul1` abliteration:
- **Task:** Build a Raft consensus implementation + binary CRC32 WAL (`>II`, `fsync`, truncation/corruption recovery) + deterministic 5-node network simulator + 30-seed fuzzer from scratch via autonomous tool calls.
- **Output:** **2,371 LOC** across 4 Python modules in 8 turns (including a single `45 KB` / `15,385`-token `write_file` call and 4 parallel `edit_file` refactors); **25/31 unit tests passed on first draft** (`TestWAL` **12/12**, `TestRaftNodeUnit` **8/9**, `TestSimulator` **5/9**).
- **Serving & coherence up to `61.5K` context:** **72/72 valid tool-call JSONs** (0 malformed), `8-gram dup = 0.0–0.5%`, prefix cache **99.3–99.7%** (`0.48–0.67 s` TTFT at `56–61K`), decode **80–103 tok/s** (think+code) and **110–140.4 tok/s** (tool calls, MTP up to **6.80 tok/round**).
- **Quality Gate (`EXPERT_TOPP=0.85`):** **100% PASS** (`toolcheck`, `anthropiccheck`, `32K` needle `26,455 tok` in `8.68 s`, executable Python unit tests, `5/5` math/logic).

> **Agent Harness Tip (`thinking_budget`):** In TensorFold `dsv41`, `reasoning_effort` alone sets a soft template hint and does **not** hard-cap `<think>` length (unbounded turns can spend `32K–49K` tokens thinking). Pass an explicit **`thinking_budget`** (e.g. `4096–8192`) in agent harnesses (`dsh`, OpenAI-compatible tool loops) to cleanly close `</think>` and transition into `tool_calls`.

### C. Reproducing the EXL3 Overlay From Scratch (FP8 → EXL3 `5.0 bpw mul1`)

If you prefer to build the overlay locally from `drowzeys`'s native FP8 weights (~94 s on 1× DGX Spark):

```bash
# 1. Build exllamav3 for sm_121 (GB10)
docker build -f abliteration/Dockerfile.exllamav3-sm121 -t local/exllamav3-quant:sm121 .

# 2. Download stock EXL3 checkpoint and drowzeys FP8 overlay
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir /srv/hf/stock-1214
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo wo_b_l10_35_1214.safetensors --local-dir /srv/hf/drowzeys-fp8

# 3. Stop TensorFold to free GPU memory, then requantize all 26 layers (~94 s)
docker run --rm --gpus all --ipc=host --network none \
  -v /srv/hf:/hf local/exllamav3-quant:sm121 \
  python3 /workspace/quantize_drowzeys_exl3.py \
    --fp8-overlay /hf/drowzeys-fp8/wo_b_l10_35_1214.safetensors \
    --stock-dir /hf/stock-1214 \
    --out /hf/drowzeys-fp8/exl3_wo_b_l10_35_drowzeys.safetensors

# 4. Graft onto stock (no exllamav3 needed for grafting)
./abliteration/install_overlay.sh \
  --stock /srv/hf/stock-1214 \
  --overlay /srv/hf/drowzeys-fp8/exl3_wo_b_l10_35_drowzeys.safetensors \
  --dst /srv/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-ablit \
  --force
```

---

## 2. Fixing RoCE First-Prefill `PoolExhausted` on Skewed Boots (`patch 0079`)

If your 2× DGX Spark pair boots with >120 s load skew between ranks (e.g. warm vs cold page cache) and fails every first request on `COMM_BACKEND=roce` with `operation 7 failed (PoolExhausted)` while `nccl` or `DRAFTS=0` works ([MiaAI-Lab #158](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/158)):

- **Root cause:** `sg.Sessions.init()` and `dspark_dev.initFull()` issue 4-byte RoCE `Agreement` collectives **before** `comm.barrier()`, tripping `tp_roce`'s 120 s GPU spin timeout and poisoning `a.state[2] = 1`; `Agreement` never called `comm.check()`, so `pool_growth.reserve()` downloaded `[0, 0]` and misreported `PoolExhausted`.
- **Drop-in patch until upstream merges:** copy [`patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch`](patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch) into `zig/patches-upstream/` of `MiaAI-Lab v1.4` (`0001–0078`) and rebuild (`./scripts/prepare.sh`).
- **Independently verified on a second 2× OEM DGX Spark pair** by `@Majestic81` ([TensorFold #8461](https://github.com/ashhart/TensorFold/pull/8461)): `56.63 tok/s` single-stream / `120.81 tok/s` 4-stream on RoCE (vs `32.7 / 56.2` on NCCL), 72-request agentic load with **0 failures and 0 engine error lines**.

---

## 3. 2× DGX Spark (`GB10`) C=1 100% Lossless Turbo Benchmarks

All tests run on **2× NVIDIA DGX Spark (`GB10`, 200GbE dual-rail CX7 RoCEv2)**, `CONTEXT=1048576`, `VISION=1`.

### Winning Lossless Configuration (`configs/local.sh.c1-lossless-example`)
- `PARALLEL=2` + `SESSION_SLOTS=1` + `SESSION_RAM_MIB=512` (multi-slot prefix cache is built into `MiaAI-Lab main`)
- `POOL_TOKENS=1572864` (1.5M `v1.4` default, `+0.88 GiB/rank` headroom while keeping 1M per-stream context; optionally `2097152` with `SPARK_ATTIC=auto`)
- `MEMGUARD_GIB=2.0` (matches `FLOOR_HARD_GIB=2.0`; prevents false `Exit 137` kills on `2.46 GiB` transient dips during 100K+ bursts)
- `EMC=0`, `EXPERT_TOPP=0.85`
- `MHC_PROJ_MIN_ROWS=2` (enables 0059 fused deferred `proj_coef` on 2..5-row `C=1` verify)
- `DSPARK_NARROW=0` + `DSPARK_FORCE_W=5` (removes `W=3` narrow throttle for `C=1`)
- `ROCE_CPU=18` (pins RoCE busy-spin proxy to `3.9 GHz` Cortex-X925 P-core; GB10 CPUs `0-4, 10-14` are `2.8 GHz` A725 E-cores, CPUs `5-9, 15-19` are `3.9 GHz` X925 P-cores, and `TF_TP_PLAN_PIN=auto` takes CPU `19`)
- `COEF_LATE=1` + `LIN2_CLUSTER=1` (`calib-zig`: draft `3.49 ms`, verify `1/2/4/6/8/16` rows = **`20.9 / 25.8 / 32.0 / 39.3 / 46.2 / 61.4 ms`**)

### Measured Results (`C=1`, Single Stream)

| Workload | 1214 Stock Default | **1214 Lossless C=1 Turbo** | Notes |
|---|---:|---:|---|
| `T=1.0` prose (RU, 1:1 test) | 69.9 tok/s | **72.2 tok/s** | `+3.3%`, lossless |
| `T=1.0` prose + `thinking=high` | 58.9 tok/s | **59.8 tok/s** | 3-prompt avg, `768` tok |
| `T=0.0` greedy text (`none`) | 71.1 tok/s | **72.8 tok/s** (`80.2` RU) | low-variance kernel probe |
| `T=0.7` code + `thinking=med` | — | **93.1 tok/s** | Rust + Python asyncio |
| `T=1.0` `code-new` (1:1 test) | ~103 tok/s | **111.2 tok/s** | beats 1017 e19 (`111.0`) |
| `T=0.0` `code-new` (1:1 test) | 103.5 tok/s | **116.7 tok/s** | `+12.8%` vs default |
| `T=1.0` `copy-edit` (1:1 test) | — | **178.1 tok/s** | `3125` out tok |
| `T=0.0` `copy-edit` (1:1 test) | ~175 tok/s | **182.9 tok/s** | beats 1017 e19 (`173.4`) |
| OpenAI `prediction` copy-draft (warm) | — | **192.6 tok/s** | `ttft 0.196 s` |
| `16K` cold prefill | ~3000 tok/s | **3,008 tok/s** | `12.3K` tok in `4.09 s` |
| `16K–61K` multi-turn prefix reuse | `4.1–20 s` (`0%` cached) | **`0.35–0.67 s` (`99.3–99.7%` cached)** | **~12–30× TTFT speedup** |
| Post-bench `MemAvailable` (head / worker) | — | **4.65 GiB / 4.26 GiB** | zero floor warnings |

### Documented Negative Results (Avoid These on C=1 GB10!)

| Knob Tested | Observed Impact | Why Rejected |
|---|---|---|
| `PARALLEL=1` | Disables `MARKOV_FP8` / `slot_drafts` | `sv.slot_drafts=false` when `slots == 1`; use `PARALLEL=2` |
| `EMC=1` | **`-9.1%` prose, `-15.3%` code** | Patch `0047` disables `MARKOV_FULL` + `MARKOV_FP8` under `EMC=1` |
| `EXPERT_TOPP=0.80` | Slower on `T=1.0` prose (`70.7` vs `72.4`) | Also failed 16K instruction-following test (`0.85` passes 100%) |
| `L2PF_PACE_GBPS=185` | **`-13%` on copy-draft** (`190 → 165 tok/s`) | `+15%` latency regression on 12–16-row verify; keep `150` |
| `DENSE_PDL=1` | `+0.9..2.8 ms` slower on verify `6..16` | Keep `0` |
| `DS_EXPERT_TOPP=0.78 MODE=3` | `0 ms` draft saving, `-5%` acceptance | Keep off |
| `MEMGUARD_GIB=2.5` (with 2M pool) | False `Exit 137` kill at `2461 MiB` | Align `MEMGUARD_GIB=2.0` with `FLOOR_HARD_GIB=2.0` |
| `SESSION_RAM_MIB=1024` | Drops head `MemAvailable` to `3.82 GiB` | Triggers floor warning; `512` keeps `4.65–6.26 GiB` free |

---

## 4. Upstream Contributions

| Repo | PR | Summary | Status |
|---|---|---|---|
| `ashhart/TensorFold` | [#8461](https://github.com/ashhart/TensorFold/pull/8461) | RoCE boot barrier before session/draft collectives + `Agreement`/launch failure checks | Open (7/7 CI green, 2× OEM Spark verified) |
| `ashhart/TensorFold` | [#8395](https://github.com/ashhart/TensorFold/pull/8395) | `TF_TP_ROCE_CPU=auto` hybrid P-core selection (avoids `TF_TP_PLAN_PIN`) | Open (7/7 CI green) |
| `ashhart/TensorFold` | [#8410](https://github.com/ashhart/TensorFold/pull/8410) | `json_copy` unit tests & edge-case coverage | Open (7/7 CI green) |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#172](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/172) | Boot-safe `systemd/supervise.sh` wrapper | **Merged** |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#200](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/200) | Patch `0079` backport of `#8461` (`Fixes #158`) | Open (`CLEAN`, `79/79` verified) |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#171](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/171) | Verified `C=1` lossless `local.sh` example & GB10 P-core docs | Open (`CLEAN`) |
| `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo` | [PR #1](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo/discussions/1) | Pre-quantized EXL3 `5.0 bpw mul1` `651 MB` overlay + requantizer | Open |

---

## Credits & Attribution

- **[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** — 2× DGX Spark EXL3 `2.9bpw` checkpoint, TensorFold patches `0001–0078`, and recipe infrastructure.
- **[drowzeys](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo)** — `Keys 5120-d rank-1 λ=3.5` anchored `attn.wo_b` abliteration weights and methodology.
- **[turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)** — EXL3 `mul1` quantization kernels.
- **[ashhart/TensorFold](https://github.com/ashhart/TensorFold)** — Dual-Spark TP2 RoCEv2 inference engine.

## License

MIT — see [`LICENSE`](LICENSE). (Model weights remain governed by their respective upstream Hugging Face licenses/gates.)
