# DeepSeek-V4.1-Flash-1214 — 2× DGX Spark (`GB10`) Toolkit

[![CI](https://github.com/npushkarev/dsv41-1214-dgx-spark-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/npushkarev/dsv41-1214-dgx-spark-toolkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![HF Collection](https://img.shields.io/badge/HuggingFace-DGX%20Spark%20Collection-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/zerozik/deepseek-v41-flash-1214-2-nvidia-dgx-spark-gb10-6b253f211aad95663a3fbdd0)
[![HF All-in-One](https://img.shields.io/badge/HuggingFace-All--in--One%20Ablit%2BHigh--IQ-0EA5E9)](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit-High-IQ)
[![HF Full Checkpoint](https://img.shields.io/badge/HuggingFace-EXL3%202.9bpw--Ablit%20(Full)-orange)](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit)
[![HF Overlay](https://img.shields.io/badge/HuggingFace-EXL3%205.0bpw%20Overlay%20(651MB)-yellow)](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit)
[![HF High-IQ Overlay](https://img.shields.io/badge/HuggingFace-High--IQ%20K6%2FK8%20Overlay%20(4.8GiB)-blueviolet)](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-high-iq-overlay)
[![HF Benchmarks](https://img.shields.io/badge/HF%20Dataset-DGX%20Spark%20Benchmarks-green)](https://huggingface.co/datasets/zerozik/dsv41-1214-dgx-spark-benchmarks)
[![Sec-Audit](https://img.shields.io/badge/AppSec%20Auditor-dsv41--sec--audit%20(10%2F10)-0EA5E9)](https://github.com/npushkarev/dsv41-sec-audit)

<p align="center">
  <img src="https://img.shields.io/badge/Stack-v1.6.1%2B%20DSpine2--b8%20%2B%20Looped%20v2%20(0160--0177)-0EA5E9?style=for-the-badge&logo=nvidia&logoColor=white" alt="v1.6.1+ DSpine2 + Looped v2">
  <img src="https://img.shields.io/badge/Looped%20v2%20T%3D3%20%E2%86%92%20FAST__T1-48.8%20%E2%86%92%20109.2%20tok%2Fs-76B900?style=for-the-badge" alt="Looped v2 Speed">
  <img src="https://img.shields.io/badge/75.6K%20Cold%20Prefill-5%2C513%20tok%2Fs%20(0--ULP)-22C55E?style=for-the-badge" alt="75.6K Cold Prefill">
  <img src="https://img.shields.io/badge/128K%20%2F%20256K%20Cold-3%2C659%20%2F%203%2C477%20tok%2Fs-16A34A?style=for-the-badge" alt="128K 256K Prefill">
  <img src="https://img.shields.io/badge/JsonCopy%20Tool%20Write-208.9%20tok%2Fs-38BDF8?style=for-the-badge" alt="JsonCopy">
  <img src="https://img.shields.io/badge/Warm%20Boot%20Load-43.5%20s-F59E0B?style=for-the-badge" alt="Boot Load">
  <img src="https://img.shields.io/badge/AIME25%2BHMMT25%20%2F%20Hard-15%2F15%20(100%25)%20%C2%B7%2018%2F18-A78BFA?style=for-the-badge" alt="Benchmarks">
</p>

<p align="center">
  <img src="assets/gb10_speed_dashboard.svg" alt="DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark GB10 Speed Dashboard" width="100%">
</p>

Production companion toolkit for running **[DeepSeek-V4.1-Flash-1214](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** (`EXL3 v3 2.9bpw mul1`, 1M native context, vision) on **2× NVIDIA DGX Spark (`GB10`)** over dual-rail 200GbE ConnectX-7 RoCEv2:

- **One-command `drowzeys λ=3.5` EXL3 `5.0 bpw mul1` overlay installer** (`651 MB` drop-in onto your existing stock checkpoint — no second 199 GiB download, no `exllamav3` build) + full MXFP8 → EXL3 requantizer (`94 s` on 1× Spark).
- **Verified `300`-generation refusal & consistency evaluation** (`0/300` hard refusals, `0.0%` false refusals) + **61.5K-context multi-turn agentic coding benchmark**.
- **NEW — Selective `Max-IQ` Half-Bit EXL3 `mul1` Overlay + Real Math/Code Head-to-Head (`15/15` `100.0%` AIME 2025 Hard-10 + HMMT Feb 2025 Hard-5, `13/15` `86.7%` HumanEval+):** [`high-iq/quantize_max_iq.py`](high-iq/quantize_max_iq.py) & [`high-iq/graft_max_iq.py`](high-iq/graft_max_iq.py) upgrade routed experts across `L18..31` (`2.5→3.0/3.5 bpw`) and `drowzeys λ=3.5` `L10..35 attn.wo_b` (`5.0→6.0 bpw`) for **`3.25×–7.71×` lower NMSE** while keeping full 1M context on 2× DGX Spark. In blind head-to-head math & coding evaluation against cloud FP8 endpoints, the local 2× DGX Spark `Max-IQ` + `Looped` stack scored **`15/15` (`100.0%`) on AIME 2025 Hard-10 + HMMT Feb 2025 Hard-5** and **`13/15` (`86.7%`) on HumanEval+**, ahead of Cloud FP8 `DeepSeek-V4.1-Flash-1214` (`14/15` math) and `DeepSeek-V4-Pro` (`9/15` math) while using **`-23.6%` fewer tokens**.
- **NEW — `5,513 tok/s` `0-ULP` Cold Prefill, `TF_DSV41_NON_BOS_GUARD=1`, & Long-Context UMA Guardrail (`PF_WS_FLOOR_GIB=3.2`):**
  - **75.6K cold prefill hits `5,513.2 tok/s`** (`13.72 s`, `100%` needle recall; `73.4K` cold prefill `4,812–5,436 tok/s` under concurrent `C=2` load — **`+48%`** over the earlier `3,727 tok/s` record) with `0-ULP` grouped prefill (`PF_GROUP=4`), row-sharded TP2 mHC/attn/router (`MHC_PF_SPLIT=1`, `PF_ATTN_OWN=1`, `ROUTER_OWN=1`), `ATTN_PF_CUDA`/`ATTN_PF_X8`, `GM_FP8_WIDE=4096`, and `LAYER_TURNS=250`.
  - **`TF_DSV41_NON_BOS_GUARD=1`:** closes 22 BOS-sink experts across 19 layers for non-BOS tokens (`4/4` router gate SHA-256 verified), eliminating short-greeting corruption (`5/5` clean greetings).
  - **Long-context UMA stability (`PF_WS_FLOOR_GIB=3.2`):** keeps a `+1.2 GiB` dynamic prefill workspace floor above `MEMGUARD_GIB=2.0` so multi-branch `Max` sessions on `60K–167K` prompts never dip into `memguard` — verified on a live **`73.4K`-token `C=2` `Max` stress test (`588.5K` total prompt tokens, `98.6%` RAM prefix-cache hit, `min MemAvailable = 4.46 GiB` head / `4.79 GiB` worker, `0` kills, `0` errors)**, with upstream `logprobs`-capability caching eliminating repeated `400` logprobs retries.
  - **Independent community adoption:** PLI Labs' [`DGX-MegaSpeed-Honeypot`](https://github.com/PLI-Labs/DGX-MegaSpeed-Honeypot) (`SparkIndex 77.2`) independently adopted and credited `npushkarev`'s `PF_MOE_FP8` (`#257`) Blackwell FP8 MoE prefill kernels.
- **NEW — Native `DSpine2-b8` v3 Drafter + `0xMagnus` Looped v2 Recurrent-Depth Adaptive Compute ([`patches/0169-dsv41-0169-dspine2-b8.patch`](patches/0169-dsv41-0169-dspine2-b8.patch), [`patches/0170-dsv41-0170-loop-lora-cd-halt.patch`](patches/0170-dsv41-0170-loop-lora-cd-halt.patch), [`configs/local.sh.dspine2-loop-v2-example`](configs/local.sh.dspine2-loop-v2-example)):** full native TensorFold `sm_121` CUDA/Zig port combining [`tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8`](https://huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8) (`W=5`/`W=8`, MXFP4 tail, CUDA graphs, `dev_overlap`, `6.8–7.1 ms` pass) with [`0xMagnus/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214) v2 (`L24..35` 3-pass core + `L36..39` coda `r=24` 7-site `LoopLoRA`, pre-folded 14-tensor `horizon_cond`, branchless **L35 `halt_head` `τ=0.50`**, **`LoopCD-Hidden` `ω=0.30`**, unified `p0→p1/p2` SWA KV mirroring, per-depth `T=1/2/3` draft calibration, and `<think>`→`FAST_T1` gearshift):
  - **GB10 kernel verification vs PyTorch:** `halt_head`, `mask_rows_bf16`, `swa_mirror` = **`0-ULP` (`max_diff = 0.0`)**; `entry + horizon_cond` = `≤1 BF16 ULP`; **Gate 0B (`LOOP_ZERO=1`, `T=3`)**: **`0-ULP` bit-exact** (`686/686` tokens vs `T=1`).
  - **Live 2× DGX Spark (`ablit-high-iq`, `1M` ctx, `VISION=1`, `effort_think`, `LOOP_HIGH=3`, 4K-tuned RAM):** **`18/18` PASS** (10 standard + 8 Olympiad/Crypto/Digit-DP), **`4/4` stress** (`C=2` mixed-effort `low`+`high`, 3-turn SWA mirror, DSML tools, uncensored kernel SLUB UAF), **`73.2 tok/s`** at `low`/`medium` (`T=1`, zero speed tax), **`47.4–48.8 tok/s`** inside `<think>` (`T=3`, peak `55.2 tok/s`) → instant **`99.2–109.2 tok/s`** (`174.05 tok/s` peak on code) `FAST_T1` answer gearshift, **`10–58%` fewer thinking tokens** on hard math/DP problems, **full `4,096`-row (`PF_4K`) prefill active with zero warnings (`3,411 tok/s` cold)**, **`7.0 / 6.6 GiB`** free RAM (`41.6 s` warm boot).
- **NEW — `dsv41-deep` "Neon-Mode" Effort-Aware Test-Time Scaling + `S*`/SymPy/ASan Proxy ([`tools/dsv41_deep_proxy.py`](tools/dsv41_deep_proxy.py), `v4.0.0`):** zero-dependency OpenAI `/v1/chat/completions` & `/v1/responses` (Codex) proxy in front of TensorFold routing a single native model (`DeepSeek-V4.1-Flash-1214`) by `reasoning_effort` (`none/minimal/low/medium` → fast `T=1` passthrough; `high` → `Looped v2`; `xhigh` → `N=3` wave-parallel `C=2`; `max` → `N=4` wave-parallel `C=2` + Critic), featuring **`S*` Execution-Grounded Test Synthesis**, **SymPy/NumPy Math Oracle**, **C/C++ ASan+UBSan + `nvcc -c` + SQLite/JSON/YAML + multi-file Docker (`--network none`) verification**, **Post-Synthesis Self-Repair with rollback**, **Live-Thinking Gated-Content Streaming**, **client-disconnect cancellation**, **Failure-Triggered Agentic TTS**, full **`/v1/responses` streaming parity**, KV prefix-cache preservation, and `>512 KiB` strict-tool grammar fallback. **Live 4-task A/B on 2× DGX Spark:** **`dsv41-fast` `1/4` (`31.4 s`) → `dsv41-deep` `4/4` (`122.8 s` `C=1`; `18.3–24.8 s` live `C=2`) & `dsv41-max` `4/4` (`201.4 s` `C=1`; `52.5 s` live `C=2`; `1.04 s` smart 2/2 factual consensus)**.
- **NEW — Local Defensive AppSec Auditor ([`npushkarev/dsv41-sec-audit`](https://github.com/npushkarev/dsv41-sec-audit)):** zero-dependency 5-stage KV-prefix-cached source-code auditor combining offline `ripgrep` + bundled `semgrep` + `ast-grep` + `bandit`, 5 targeted CWE Hunter playbooks (`--parallel 2`), `T=0.0` Skeptic + SQLite FP memory, minimal unified diff Fixer, **hardened `--network none --read-only` Docker patch verification**, and **SARIF 2.1.0** export — live benchmark on this 2× DGX Spark cluster: **`10/10` (`100.0%`) multi-language recall** (Python/JS/Go/C + `2` bonus real bugs), **`0/4` high/med/crit FPs** on clean-code controls, **`19/19` patches applied**, **`17/19` Docker patch-verify pass**, **`61.04 tok/s`** avg decode.
- **NEW — `v1.6.1+` Full-IQ + Patches `0160–0165` + Expanded Engram/KV Cache** ([`configs/local.sh.v161-full-iq-example`](configs/local.sh.v161-full-iq-example), [`benchmarks/verify_v161_stack.py`](benchmarks/verify_v161_stack.py)): unpruned Full-IQ backbone (`EXPERT_TOPP=` empty) + lossless drafter-only pruning (`DS_EXPERT_TOPP=0.85 MODE=1`) + bit-exact `ENGRAM_X8=1` & `ROUTER_EXACT=1` + full tool-grammar & cluster hardening (`0160–0165`: `#329`, `#336`, `#346/#348`, `#337`, `TensorFold #12160`, `#295`):
  - **Wave 2 (`0001–0165` Full-IQ + Expanded Cache, `VISION=1`, `17/17` health checks PASS, `0` fatal/error lines across head/worker/vision, `78/96` graphs held / `0` evictions):** **`50.3 s`** engine load (`66 s` cluster ready) · **`100%` PASS** on `#329` auto-mode DSML grammar, `#336` `tool_choice: "none"` (`10/10`, `0` empty / `0` tool_calls / `0` DSML leaks), `#345` `minLength`/`maxLength` + custom `format`, and `#346/#348` `calib meta.comm = "roce"`; **`67.28 tok/s`** greedy prose (`T=0`), **`101.29 tok/s`** fresh code (`T=0`), **`208.88 tok/s`** decode (**`180.78` e2e**, `128/128` lines `100%` exact) on `#338` JsonCopy `write_file`, **`3,649.6 tok/s`** (`13.47 s`, `3/3` needles) on `~50K` cold prefill, **`0.353 s`** prefill (`0.369 s` TTFT, `99.87%` hit) on warm `prompt_memo`, and **`9.79 → 7.06 GiB`** head / **`7.70 → 4.89 GiB`** worker `MemAvailable` min (`7.40` / `5.13 GiB` steady) with `ENGRAM_CACHE=2936000` (`2.80×` cached rows vs `1M` for `+1.00 GiB/rank`), `POOL_TOKENS=2097152`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=192`, `SESSION_RAM_MIB=1024`, and `SESSION_DISK_KEEP=4`.
- **Single-stream (`C=1`) Turbo + 4K Native FP8 MoE/Engram stack** verified on **`MiaAI-Lab v1.5.2 + patches 0119–0122`** (NVIDIA GB10 driver `595.112.07`, `EXPERT_TOPP=0.85`, `--reasoning-effort high`) with mandatory Intelligence Gate (`5/5` math, `32K`/`50.5K`/`58.6K`/`119.1K` needles, executable Python, `toolcheck`, `anthropiccheck`, `session_marks_check`):
  - **`3,545–3,727 tok/s`** (**`+24–25%`** vs `v1.4.2` `2,980 tok/s`) on **50.5K–58.6K cold prefill** · **`3,352 tok/s`** (`35.53 s`, `3/3` needles) on **119.1K cold prefill** · warm prefix cache **`0.344–0.355 s`** (`50.5K`) / **`0.690 s`** (`119.1K`) (**0 `PF_4K` fallbacks**)
  - **`62.71 tok/s` mean** (peak **`67.15 tok/s`**, **`+5.4%`** vs `0113`, **`-8.5%` ms/round**) on controlled `T=1.0` `thinking=high` prose · **`72.0–82.6 tok/s`** greedy prose (`T=0`, `dup8=0.0`) · **`118.1 tok/s`** fresh code · **`127.7 tok/s`** executable Python codegen · **`193.9 tok/s`** history code-edit · **`215.4 tok/s`** OpenAI `prediction` edit
  - **`v1.5.2` memory reclaim + FP8 Engram (`0122`, `-314.4 MB` cluster):** cold boot drops **`419.5 s → 303.6 s`** (**`-27.6%`**), freeing **`11.4 / 10.0 GiB`** at boot (**`8.4 / 7.9 GiB`** under `50.5K` load at `1.5M` pool) — unlocking **`POOL_TOKENS=2097152`** (`2×1M`), **`ENGRAM_CACHE=2097152`** (`4×` LRU, eliminating NVMe stalls), **`SESSION_RAM_MIB=2048`** (`4×`), and **`GRAPHS_MAX=96`** (`0` graph evictions) with **`7.5 / 6.4 GiB`** still free under full load!
- **NEW — All-in-One Ready-to-Run Ablit + High-IQ Checkpoint ([`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit-High-IQ`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit-High-IQ)), Native TensorFold v1.5.0 `high-iq-k6k8.tfdelta` (`4.82 GiB`, `target_sha256: 60579d10...`) in [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-high-iq-overlay`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-high-iq-overlay) ([`high-iq/`](high-iq/)), Max-IQ Half-Bit Quantizer/Grafter ([`high-iq/quantize_max_iq.py`](high-iq/quantize_max_iq.py), [`high-iq/graft_max_iq.py`](high-iq/graft_max_iq.py)), & `dense_gb10` `k2=12` unlock ([`patches/0168-dsv41-0168-dense-gb10-k12.patch`](patches/0168-dsv41-0168-dense-gb10-k12.patch), [PR `#362`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/362)):** upgrades all `621` always-active dense matrices (`2,484` tensors) for only **`+467.5 MiB/rank`** (`TP=2`) while keeping `L10..35 attn.wo_b` (`drowzeys λ=3.5` abliteration) **100% bit-for-bit untouched** — `head` `6→8 bpw` (**`9.56×`** NMSE reduction, `0.000603→0.000063`), `mtp` DSpark drafter `4→6 bpw` (**`14.69×`** NMSE reduction, `0.004460→0.000304`), `shared_experts` `5→6 bpw` (**`4.74×`**), and `attn` excl. `L10..35 wo_b` `5→6 bpw` (**`5.31×`**), with selective `--groups head,mtp|all` grafting and native `high-iq-k6k8.tfdelta` delta distribution; `quantize_max_iq.py` & `graft_max_iq.py` extend this further to verified `drowzeys λ=3.5` `L10..35 wo_b` `K=6` upgrades + half-bit `2.5→3.0/3.5 bpw` routed experts; unlocking `WK=8` split-K for `6.0 bpw` (`k2=12`) cuts High-IQ decode step time **`39.14 → 38.40 ms/rnd`** (`-0.74 ms/rnd`; `greedy_prose_ru` **`74.76 → 79.55 tok/s`**, `+6.4%`; TTFT sum **`4.02 → 3.80 s`**, `-5.5%`).
- **NEW — `0-ULP` Certified 4-bit / 5-bit TC Shadow `lm_head` Screen ([`patches/0167-dsv41-0167-certified-head-screen.patch`](patches/0167-dsv41-0167-certified-head-screen.patch), [MiaAI-Lab PR `#361`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/361), [TensorFold `#11924` receipts](https://github.com/ashhart/TensorFold/issues/11924#issuecomment-8129208095)):** opt-in `HEAD_SCREEN=0|4|5` (`TF_DSV41_HEAD_SCREEN`), coalesced `[ceil(V/8), K/64, 32]` `mma.sync.aligned.m16n8k16` shadow scan + exact BF16 rescore for both greedy and exact `min_p`, verified on real `DeepSeek-V4.1` `head.weight` on GB10 (`sm_121`): **`2.88×–3.05×`** (`0.918–0.995 ms` vs `2.74–2.90 ms` BF16) at 4-bit and **`2.22×–2.50×`** (`99.997%` pruned even at `M=16, min_p=0.05`) at 5-bit, `0` token/BF16/`min_p` diffs, **`0 errors`** in `compute-sanitizer --tool memcheck`.
- **Upstream engine contributions:** **`7` merged + `1` open** in `ashhart/TensorFold` (merged: `#8461`, `#8395`, `#8410`, [`#10346`](https://github.com/ashhart/TensorFold/pull/10346)/`#10446`, [`#10347`](https://github.com/ashhart/TensorFold/pull/10347)/`#10435`, [`#10348`](https://github.com/ashhart/TensorFold/pull/10348)/`#10437`, [`#10373`](https://github.com/ashhart/TensorFold/pull/10373)/`#10443`; open: [`#10374`](https://github.com/ashhart/TensorFold/pull/10374)) + `MiaAI-Lab` shipped `#172`, `#200`, `#236`, `#171` + open `MiaAI-Lab` PRs [`#257`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/257), [`#262`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/262), [`#263`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/263), [`#352`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/352) (`#336`), [`#353`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/353) (`#329`), [`#354`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/354) (`#295`), [`#356`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/356) (`#330`), [`#357`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/357) (`#160`), [`#358`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/358) (`#337`), [`#361`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/361) (`HEAD_SCREEN=0|4|5`), and [`#362`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/362) (`dense_gb10` `k2=12`).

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
| [`high-iq/install_high_iq_overlay.sh`](high-iq/install_high_iq_overlay.sh) | One-command installer for the `4.8 GiB` High-IQ Selective Bpw EXL3 `mul1` overlay (`head 6→8`, `mtp 4→6`, `shared/attn 5→6 bpw`, `L10..35 wo_b` protected, `--groups head,mtp|all`); HF repo [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-high-iq-overlay`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-high-iq-overlay) also ships native TensorFold v1.5.0 **`high-iq-k6k8.tfdelta`** (`4.82 GiB`, `target_sha256: 60579d10...`). |
| [`high-iq/graft_high_iq_overlay.py`](high-iq/graft_high_iq_overlay.py) | Self-verifying variable-`K` shard grafter supporting EXL3 trellis bitwidth upgrades, `.mul1` parity, default `L10..35 wo_b` protection, selective `--groups`, and `index.json` `total_size` updates. |
| [`high-iq/quantize_high_iq_overlay.py`](high-iq/quantize_high_iq_overlay.py) | Reproducible GB10 `sm_121` quantizer (BF16 `head` + OCP MXFP8 dense layers → `EXL3 mul1 K=6/8`) with per-matrix stock-NMSE & strict-improvement self-checks across all `621` matrices. |
| [`high-iq/quantize_max_iq.py`](high-iq/quantize_max_iq.py) | **NEW — Pure Max-IQ selective half-bit EXL3 `mul1` quantizer** on top of `*-ablit-high-iq`: upgrades `drowzeys λ=3.5` `L10..35 attn.wo_b` `5.0→6.0 bpw` (`K=6`) + official MXFP4 routed experts `2.5→3.0/3.5 bpw` (`L18..25`, `L24..31`, optional `L32..35`) with mandatory before/after NMSE self-checks and resumable per-layer overlays. |
| [`high-iq/graft_max_iq.py`](high-iq/graft_max_iq.py) | **NEW — Streaming half-bit (`k2 % 8 == 0` / `trellis.shape[2] % 8 == 0`) EXL3 overlay grafter**: streams one base shard at a time, supports `2.5→3.0/3.5 bpw` routed experts & `drowzeys λ=3.5` `wo_b K=6` upgrades (strictly blocking `L10..35 wo_b` unless BOTH `--allow-drowzeys-wob` and verified `drowzeys λ=3.5` metadata are present), hardlinks untouched shards, and updates `index.json` `total_size`. |
| [`high-iq/EXL3_HIGH_IQ_META.json`](high-iq/EXL3_HIGH_IQ_META.json) | Verified `621`-matrix fidelity log (`head 9.56×`, `mtp 14.69×`, `shared 4.74×`, `attn 5.31×` NMSE reduction; `+467.5 MiB/rank` at `TP=2`). |
| [`patches/0177-dsv41-0177-top-cache-stream-direct.patch`](patches/0177-dsv41-0177-top-cache-stream-direct.patch) | Opt-in `TF_DSV41_TOP_CACHE=1` (`TOP_CACHE`, 4,096-key shared-memory radix-select cache in `tf_dsv41_top_cached`) & `TF_DSV41_STREAM_DIRECT=1` (`STREAM_DIRECT`, split-512 direct stream layout in `longpf.zig`, `#351`). |
| [`patches/0176-dsv41-0176-pack12.patch`](patches/0176-dsv41-0176-pack12.patch) | Opt-in `TF_DSV41_PACK12=0\|off\|router\|mhc\|both` (`PACK12`, `#367`): bit-exact 12-bit weight packing for router gates and/or mHC mixers on decode windows `≤16` rows (`~0.76×` bytes read, `~183 MiB/rank` for `both`, verified via GPU readback at boot). |
| [`patches/0175-dsv41-0175-topk-draft-choose.patch`](patches/0175-dsv41-0175-topk-draft-choose.patch) | Opt-in bit-exact sampling accelerators (`#371`): `TF_DSV41_DRAFT_TOPK=1` (`DRAFT_TOPK`, bounded `top_k ∈ 1..64` draft draw with NaN/Inf fallback) & `TF_DSV41_CHOOSE=par` (`CHOOSE=par`, 256-thread parallel FP64 verifier token choice). |
| [`patches/0174-dsv41-0174-gap-host-work.patch`](patches/0174-dsv41-0174-gap-host-work.patch) | Opt-in `TF_DSV41_GAP=1` (`GAP=1` or comma/space-separated `count,collect,head,shared_keep,spec_warm`, `#365`): overlaps inter-round host work while the GPU pass runs, eliminating host-gap bubbles between speculative rounds. |
| [`patches/0173-dsv41-0173-mhc-stores.patch`](patches/0173-dsv41-0173-mhc-stores.patch) | Opt-in `TF_DSV41_PF_MHC_STORES=1` (`PF_MHC_STORES`, `#370`): switches `mhc_pf.cu` prefill partial writes to 16-byte vectorized stores wherever aligned. |
| [`patches/0172-dsv41-0172-plain-bf16-shared-plan.patch`](patches/0172-dsv41-0172-plain-bf16-shared-plan.patch) | Opt-in `TF_DSV41_PLAIN_BF16_SHARED_PLAN=1` (`SHARED_BF16_PLAN=1`, `#357` / `#160`): rebased for the `0170+` Looped v2 stack with best-effort per-shape `cublasLtMatmulAlgoCheck` fallback to the stock heuristic (supersedes `0166` on `0170+`). |
| [`patches/0171-dsv41-0171-engram-reader-off-the-plan-cpu.patch`](patches/0171-dsv41-0171-engram-reader-off-the-plan-cpu.patch) | `#368` CPU-19 Engram fix (`plan_cpu.zig`): moves Engram reader/gate threads off the pinned plan CPU (`TF_TP_PLAN_PIN`) onto remaining fast P-cores (avoiding the RoCE proxy CPU) so Engram I/O never starves behind the plan thread. |
| [`patches/0170-dsv41-0170-loop-has-wo-a-fuse-woa.patch`](patches/0170-dsv41-0170-loop-has-wo-a-fuse-woa.patch) | `fix_0169_loop_has_wo_a`: adds `Options.loop_has_wo_a` on top of Looped v2 so 7-site `wo_a`-free adapters (`0xMagnus` v2) keep `attn → wo_a.xh` fused while preserving unrotated BF16 `L.oa` for `wo_b` LoRA. |
| [`patches/0170-dsv41-0170-loop-lora-cd-halt.patch`](patches/0170-dsv41-0170-loop-lora-cd-halt.patch) | Native TensorFold port of [`0xMagnus/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214) v2 (`11` CUDA kernels in `glue.cu`): `r=24` 7-site `LoopLoRA`, 14-tensor `horizon_cond`, branchless **L35 `halt_head`** (`TF_DS_LOOP_HALT_TAU=0.50`), **`LoopCD-Hidden`** (`ω=0.30`), unified `p0→p1/p2` SWA KV mirroring, per-depth `T=1/2/3` draft calibration, `<think>`→`FAST_T1` gearshift, and full `DSpine2-b8` v3 compatibility. |
| [`patches/0169-dsv41-0169-dspine2-b8.patch`](patches/0169-dsv41-0169-dspine2-b8.patch) | Native TensorFold port of [`tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8`](https://huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8) v3 parallel 3-pillar speculative drafter (`[21,37,38,39]` taps, MXFP4 tail, CUDA graphs, `dev_overlap`, `W=5`/`W=8`, `6.8–7.1 ms` draft pass, `4.48 GiB/rank`). |
| [`patches/0168-dsv41-0168-dense-gb10-k12.patch`](patches/0168-dsv41-0168-dense-gb10-k12.patch) | Unlocks `dense_gb10` 8-warp split-K (`WK=8`) in `block.zig` for `6.0 bpw` (`k2=12`) dense EXL3 `mul1` projections (`39.14→38.40 ms/rnd`, `greedy_prose_ru 74.76→79.55 tok/s`, TTFT `-5.5%` on High-IQ, [PR `#362`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/362)). |
| [`patches/0167-dsv41-0167-certified-head-screen.patch`](patches/0167-dsv41-0167-certified-head-screen.patch) | Opt-in `TF_DSV41_HEAD_SCREEN=0|4|5` (`HEAD_SCREEN`): `0-ULP` certified 4-bit/5-bit GS=64 coalesced TC shadow LM-head screen for greedy & exact `min_p` (`2.88×–3.05×` 4-bit, `2.22×–2.50×` 5-bit, `99.997%` pruned at `M=16 min_p=0.05`, `0 errors` `compute-sanitizer`, [PR `#361`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/361)). |
| [`patches/0160-server-0160-dsml-auto-grammar-and-ascii-recovery.patch`](patches/0160-server-0160-dsml-auto-grammar-and-ascii-recovery.patch) | `TOOL_GRAMMAR=1` auto-mode triggers on native `<｜DSML｜ calls>` / `<｜DSML｜tool_calls>` + spaced-ASCII `< \| DSML \| calls>` drift recovery + safe `invoke name="tool_call"` wrapper unwrapping (`#329`). |
| [`patches/0161-server-0161-tool-choice-none-suppress-and-truncated-opener.patch`](patches/0161-server-0161-tool-choice-none-suppress-and-truncated-opener.patch) | `stripSuppressed` fixes truncated DSML openers at `max_tokens` + opt-in decode-time DSML suppression grammar (`TOOL_NONE_GRAMMAR=1` / `TENSORFOLD_TOOL_NONE_GRAMMAR=1` / `TF_DSV41_TOOL_NONE_GRAMMAR=1`) under `tool_choice: "none"` with `tools` (`#336`). |
| [`patches/0162-dsv41-0162-calib-config-id-comm-backend.patch`](patches/0162-dsv41-0162-calib-config-id-comm-backend.patch) | Includes resolved communicator backend (`roce`/`nccl`) + `TF_COMM_BACKEND` in `calibConfigId` (`dsv41-calib-v14-comm`) and records `meta.comm` in stored `calib-zig-*.json` files (`#346`/`#348`). |
| [`patches/0163-sessions-0163-identity-evict-and-disk-fault-survival.patch`](patches/0163-sessions-0163-identity-evict-and-disk-fault-survival.patch) | Cross-rank session spills/restores/rewinds keyed by stable logical entry identity (protocol `v7`), follower survives single-rank NVMe file write refusal (sync + async parks), stale file replacement + multi-rank `fresh_start`, removes over-strict `Pool.Slot.ensure` check (`#337` / `TensorFold #11885`). |
| [`patches/0164-core-0164-bound-held-warm-passes.patch`](patches/0164-core-0164-bound-held-warm-passes.patch) | Bounds held idle-only `warm` passes to `32` (evicting oldest first) and supersedes older queued turns of the same conversation (`TensorFold #12160` / `PR #12161`). |
| [`patches/0165-dsv41-0165-engram-io-reap-timeout-and-gate-wait.patch`](patches/0165-dsv41-0165-engram-io-reap-timeout-and-gate-wait.patch) | Hardens Engram IO/gate against silent NVMe stalls past RoCE's `120 s` watchdog: zero-spin `45 s` `IORING_ENTER_EXT_ARG` `waitRing` timeout (`-ETIME` → `EngramReadFailed`) + `45 s` `aioReap` deadline + lowers `TF_DSV41_ENGRAM_WAIT_S` default from `300 s` to `60 s` (`#295`). |
| [`patches/0166-dsv41-0166-plain-bf16-shared-plan.patch`](patches/0166-dsv41-0166-plain-bf16-shared-plan.patch) | Opt-in `TF_DSV41_PLAIN_BF16_SHARED_PLAN=1` (`SHARED_BF16_PLAN=1`, default `0`): reuses a single non-split-K (`splitK=1`) 2-row cuBLASLt heuristic across decode widths `m<=16` for batch-invariant greedy BF16 GEMMs; verified on GB10 (`646 -> 0` row-0 BF16 bit diffs across all 5 `.plain` projections × `M=1..16`, [PR `#357`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/357), `#160`). |
| [`patches/0119-dsv41-0119-x3gm-fp8-qmma.patch`](patches/0119-dsv41-0119-x3gm-fp8-qmma.patch) | Opt-in native `sm_89+`/`sm_121` FP8 E4M3 (`QMMA.16832`) routed MoE EXL3 prefill (`TF_DSV41_PF_MOE_FP8=1`) across all 7 half-bit widths `K2 ∈ {3,4,5,6,7,8,10}` ([MiaAI-Lab #257](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/257)). |
| [`patches/0120-dsv41-0120-pf-bf16y-router-tc-ws-keep.patch`](patches/0120-dsv41-0120-pf-bf16y-router-tc-ws-keep.patch) | Opt-in BF16 `down2` epilogue (`PF_MOE_BF16_Y=1`) + Tensor Core router (`PF_ROUTER_TC=1`) + persistent 4K prefill workspace (`PF_WS_KEEP=1`) -> **`3,529–3,636 tok/s`** cold prefill ([MiaAI-Lab #257](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/257)). |
| [`patches/0121-dsv41-0121-c1-decode-turbo-and-dsml-fix.patch`](patches/0121-dsv41-0121-c1-decode-turbo-and-dsml-fix.patch) | `C=1` decode/verify kernel micro-optimizations + DSML aborted orphan parameter opener recovery ([MiaAI-Lab #262](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/262), [TensorFold #10346](https://github.com/ashhart/TensorFold/pull/10346)). |
| [`patches/0122-dsv41-0122-fp8-engram-wkv-and-cuda-fusedec-rotin.patch`](patches/0122-dsv41-0122-fp8-engram-wkv-and-cuda-fusedec-rotin.patch) | Opt-in FP8 E4M3 Engram `W_K`/`W_V` (`ENGRAM_WKV_FP8=1`, default `0`; `-157.2 MB/rank`, `2.0×` decode / `1.6×` prefill) + bit-exact native CUDA `fuse_dec` (`5.8–7.6×`), `bf16_sq_f64` `x3seg.rot_in` (`1.78–2.10×`) & paired `router_group_rot` (`50%` fewer CTAs) ([MiaAI-Lab #263](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/263); upstream TensorFold **merged** [#10373](https://github.com/ashhart/TensorFold/pull/10373)/[#10347](https://github.com/ashhart/TensorFold/pull/10347)/[#10348](https://github.com/ashhart/TensorFold/pull/10348) & [#10374](https://github.com/ashhart/TensorFold/pull/10374)). |
| [`patches/0094-dsv41-0094-per-stream-pfd-fp8-scratch.patch`](patches/0094-dsv41-0094-per-stream-pfd-fp8-scratch.patch) | Fixes multi-stream CUDA data race in upstream `0026` (`pfd_fp8_scratch`) under `PF_TBO=1 + PF_DENSE_FP8=1` (**shipped in `MiaAI-Lab v1.4.3` as `0095`**, [PR #236](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/236)). |
| [`patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch`](patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch) | Backport of [TensorFold #8461](https://github.com/ashhart/TensorFold/pull/8461) for `v1.4` (`0001–0078`) fixing [MiaAI-Lab #158](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/158) (**included in `MiaAI-Lab v1.4.1+` as `0083`**). |
| [`tools/dsv41_deep_proxy.py`](tools/dsv41_deep_proxy.py) | **NEW (`v4.0.0`) — "Neon-Mode" Effort-Aware Test-Time Scaling + `S*`/SymPy/ASan Self-Repair OpenAI proxy** (`/v1/chat/completions` + `/v1/responses` for Codex/dsh/Pult): single-model `reasoning_effort` router (`Off..Medium` `T=1`, `High` `Looped v2`, `Xhigh` `N=3` `C=2`, `Max` `N=4` `C=2` + Critic) with `S*` Test Synthesis, SymPy Math Oracle, C/C++ ASan+UBSan & `nvcc -c` Docker `--network none` verification + Self-Repair rollback, Live-Thinking Gated-Content streaming, client cancel, Failure-Triggered Agentic TTS, and `>512 KiB` tool-grammar fallback (**`1/4 → 4/4` PASS** live A/B; `C=2` **`18.3–24.8 s` / `52.5 s`**, `31/31` unit tests). |
| [`configs/local.sh.dspine2-loop-v2-example`](configs/local.sh.dspine2-loop-v2-example) | **NEW — Production `DSpine2-b8 v3 + 0xMagnus Looped v2` Full-IQ + 4K Prefill profile (`0001–0170`)** (`DSPINE2_DIR`, `LOOP_DIR`, `LOOP_PASSES=3`, `LOOP_MODE=effort_think`, `LOOP_HIGH=3`, `LOOP_HALT_TAU=0.50`, `LOOP_CD_OMEGA=0.30`, `POOL_TOKENS=1310720`, `ENGRAM_CACHE=786432`, `GRAPHS_MAX=32`, `TOOL_GRAMMAR=0` → `7.0/6.6 GiB` free, full `PF_4K` with zero warnings). |
| [`configs/local.sh.v161-full-iq-example`](configs/local.sh.v161-full-iq-example) | **Recommended `v1.6.1+ (0001–0165)` Full-IQ + Bit-Exact Speed + Expanded Cache profile** (`EXPERT_TOPP=` empty, `DS_EXPERT_TOPP=0.85 MODE=1`, `ENGRAM_X8=1`, `ROUTER_EXACT=1`, `TOOL_GRAMMAR=1`, `TOOL_NONE_GRAMMAR=1`, `ENGRAM_CACHE=2936000`, `POOL_TOKENS=2097152`, `GRAPHS_MAX=96`, `PROGRAMS_MAX=192`, `SESSION_RAM_MIB=1024`, `SESSION_DISK_KEEP=4`). |
| [`configs/local.sh.c1-lossless-example`](configs/local.sh.c1-lossless-example) | Verified `v1.5.2 + 0119–0122` `C=1` Turbo + 4K Prefill + Memory-Reclaim profile (`EXPERT_TOPP=0.85`, `POOL_TOKENS=2097152`, `ENGRAM_CACHE=2097152`, `SESSION_RAM_MIB=2048`, `GRAPHS_MAX=96`, `VISION_IDLE_UNLOAD_S=60`, `PF_4K=1`, `PF_MOE_FP8=1`, `PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `PF_WS_KEEP=1`, `ENGRAM_WKV_FP8=1`). |
| [`systemd/supervise.sh`](systemd/supervise.sh) & [`systemd/dsv41-tensorfold.service`](systemd/dsv41-tensorfold.service) | Boot-safe systemd user supervisor (merged upstream in [MiaAI-Lab #172](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/172)). |
| [`scripts/cleanup_caches.sh`](scripts/cleanup_caches.sh) | Safe `--dry-run` / `--apply` cleaner for stale `/prepared/<old-hash>` builds (`100 GB/node` each), legacy `1017` caches, and old `tensorfold-dsv41:*` tags across head + worker Sparks. |
| [`scripts/reclaim_kdump_ram.sh`](scripts/reclaim_kdump_ram.sh) | Reclaims **`+2.125 GiB`** of unified LPDDR5X RAM reserved by `kdump-tools` (`crashkernel=1G-:2048M`) on DGX Spark nodes **live at runtime** (`/sys/kernel/kexec_crash_size`, zero reboot) and persists `crashkernel=1G-:0M` in GRUB. |
| [`scripts/tune_gb10_os.sh`](scripts/tune_gb10_os.sh) | **NEW — Safe, idempotent, zero-reboot GB10 OS/UMA/NVMe/ConnectX-7 tuner** (`--dry-run` / `--maintenance-window` / `--stage-boot`): sets `vm.swappiness=1`, `vfs_cache_pressure=200`, `min_free_kbytes=65536`, `watermark_scale_factor=10`, `compaction_proactiveness=0`, `bbr`/`fq`, disables NVMe interrupt coalescing (`0x08=0`, `rq_affinity=2`, `iostats=0`), keeps UMA-safe `CX-7 rings=1024` (avoids `~3.1 GiB/node` `mlx5` Striding-RQ `page_pool` overhead on 40-ch `MTU=9000` while TensorFold uses user-space RDMA RoCEv2, pause/PFC untouched), installs `gb10-irq-pin.service` to move `mlx5` IRQs off CPUs `18–19`, and stages `NVreg_CoherentGPUMemoryMode=numa` + `nvme_core.default_ps_max_latency_us=0` for the next reboot. |
| [`benchmarks/verify_v161_stack.py`](benchmarks/verify_v161_stack.py) | Zero-dependency stdlib live verifier for `v1.6.1+ (0160–0165)`: reproduces `#329` auto-mode DSML grammar, `#336` `tool_choice="none"` (`5` seeds × thinking ON/OFF), `#345` `minLength`/`maxLength` + custom `format`, `#346/#348` `calib meta.comm`, greedy prose, fresh code, `#338` JsonCopy (`128`-line `write_file`), `~50K` cold/warm prefill (`3/3` needles), and cluster `MemAvailable` snapshots. |
| [`benchmarks/bench_prose_t1.py`](benchmarks/bench_prose_t1.py) | Controlled `C=1` `T=1.0` `thinking=high` 5-prompt EN/RU prose + `T=0.0` SHA-256 bit-exactness benchmark (`5×768 + 512 tok`). |
| [`benchmarks/results/`](benchmarks/results/) | Archived raw JSON outputs from `perf_intel_bench.py`, `bench_prose_t1.py`, `bench_prefill_fp8_ab.py`, and `quality_gate_1214.py` (`v1.4.2`, `0113`, `0114`, `v1.5.1+`, `v1.5.2` + `0119–0122`). |
| [`benchmarks/bench_prefill_fp8_ab.py`](benchmarks/bench_prefill_fp8_ab.py) | Apples-to-apples cold/warm prefill + 3-needle recall A/B harness (`60.2K` / `122.4K`) reading both wall-clock TTFT and `tensorfold.prefill_seconds`. |
| [`benchmarks/perf_intel_bench.py`](benchmarks/perf_intel_bench.py) | Unified **Performance + Intelligence Gate** A/B harness (`T=0/1` prose, fresh code, history & `prediction` edits, `50.5K` cold/warm prefill + `5/5` math, executable `IntervalMap`, parallel tool calls, `dup8`). |
| [`benchmarks/stress_100k_needle.py`](benchmarks/stress_100k_needle.py) | `103K`-token cold prefill + 3-needle (`10% / 50% / 90%`) extraction + warm prefix-cache reuse verifier. |
| [`benchmarks/quality_gate_1214.py`](benchmarks/quality_gate_1214.py) | Automated quality gate: 32K needle, executable Python unit tests, 5-problem math/logic suite, optional `toolcheck`/`anthropiccheck`. |
| [`benchmarks/ablit_refusal_check.py`](benchmarks/ablit_refusal_check.py) | Quick EN/RU refusal & coherence smoke verifier (`effort=none` & `low`). |
| [`benchmarks/bench_c1.py`](benchmarks/bench_c1.py) & [`benchmarks/speedtest_1214.py`](benchmarks/speedtest_1214.py) | Single-stream (`C=1`) throughput, `prediction` copy-draft, 16K prefill, and multi-turn prefix-cache benchmarks. |
| [`tests/test_graft.py`](tests/test_graft.py), [`tests/test_high_iq_graft.py`](tests/test_high_iq_graft.py), [`tests/test_max_iq_scripts.py`](tests/test_max_iq_scripts.py), [`tests/test_bench_parsers.py`](tests/test_bench_parsers.py), & [`tests/test_dsv41_deep_proxy.py`](tests/test_dsv41_deep_proxy.py) | Automated unit tests for EXL3 abliteration/High-IQ/Max-IQ grafters (including zero-dep stdlib synthetic safetensors header tests for half-bit `k2` widths & `drowzeys λ=3.5` `wo_b` protection), `dsv41_deep_proxy.py`, benchmark math/repetition parsers, and `cleanup_caches.sh`. |

> **Looking for earlier custom TensorFold Zig/CUDA engine patches?** See [`npushkarev/tensorfold-dsv41-gb10-patches`](https://github.com/npushkarev/tensorfold-dsv41-gb10-patches) (55 custom `e19` patches `0069–0123`, including `copy-sources`/`copy-hist`, FP8 MoE prefill, `kv-fetch-reuse`, and `W=6` draft blocks).

---

## `v1.6.1+` Full-IQ + Patches `0160–0165` + Expanded Engram/KV Cache

Built on **`MiaAI-Lab v1.6.1+`** (`TensorFold 83b5b7f1` + `0001–0165`), [`configs/local.sh.v161-full-iq-example`](configs/local.sh.v161-full-iq-example) pairs **unpruned Full-IQ decoding** (`EXPERT_TOPP=` empty, `ROUTER_EXACT=1`, bit-exact `ENGRAM_X8=1`) and lossless drafter-only pruning (`DS_EXPERT_TOPP=0.85`, `DS_EXPERT_TOPP_MODE=1`) with six production reliability patches (`0160–0165`) and expanded Engram/KV/graph caches.

### Patches `0160–0177`

| Patch | Issue / Upstream | What It Fixes / Adds |
|---|---|---|
| [`0160`](patches/0160-server-0160-dsml-auto-grammar-and-ascii-recovery.patch) | `#329` ([PR `#353`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/353)) | Triggers `TOOL_GRAMMAR=1` auto-mode on DeepSeek-V4.1 native `<｜DSML｜ calls>` & `<｜DSML｜tool_calls>`, recovers spaced-ASCII `< \| DSML \| calls>` drift on both whole and streaming replies, unwraps mutated `invoke name="tool_call"` wrappers, and resyncs past unclosed/interrupted first DSML blocks (e.g. stray `<｜User｜>` mid-parameter) so valid trailing blocks are parsed instead of swallowed while still rejecting fenced/unoffered tools. |
| [`0161`](patches/0161-server-0161-tool-choice-none-suppress-and-truncated-opener.patch) | `#336` ([PR `#352`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/352)) | Fixes `stripSuppressed` for truncated DSML openers at `max_tokens` and adds opt-in decode-time DSML suppression grammar (`TOOL_NONE_GRAMMAR=1` / `TENSORFOLD_TOOL_NONE_GRAMMAR=1` / `TF_DSV41_TOOL_NONE_GRAMMAR=1`) under `tool_choice: "none"` with `tools` offered. |
| [`0162`](patches/0162-dsv41-0162-calib-config-id-comm-backend.patch) | `#346` / `#348` | Hashes resolved communicator backend (`roce`/`nccl`) + `TF_COMM_BACKEND` into `calibConfigId` (`dsv41-calib-v14-comm`) and writes `meta.comm` into `calib-zig-*.json` so NCCL cost tables are never mis-reused on RoCE (or vice versa). |
| [`0163`](patches/0163-sessions-0163-identity-evict-and-disk-fault-survival.patch) | `#337` ([PR `#358`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/358)) | Keys cross-rank session spills (`op_sess_admit`), restores (`restoreOn`), and rewinds (`rewindOn`) by stable logical entry identity (`session_protocol` bumped to `v7`); lets followers survive single-rank NVMe file write refusals (sync + async parks) instead of crashing; replaces stale NVMe files on re-save, enables multi-rank `fresh_start`, and removes the over-strict `Pool.Slot.ensure` page check. |
| [`0164`](patches/0164-core-0164-bound-held-warm-passes.patch) | `TensorFold #12160` / `PR #12161` | Caps held idle-only background `warm` passes (`max_tokens == 0`) at `32` (evicting oldest first) and cancels/supersedes older queued warm turns of the same conversation. |
| [`0165`](patches/0165-dsv41-0165-engram-io-reap-timeout-and-gate-wait.patch) | `#295` ([PR `#354`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/354)) | Hardens Engram IO/gate against silent NVMe stalls exceeding RoCE's `120 s` watchdog: zero-spin `45 s` `IORING_ENTER_EXT_ARG` `waitRing` timeout (`-ETIME` → `EngramReadFailed`), matching `45 s` `aioReap` deadline, and lowers `TF_DSV41_ENGRAM_WAIT_S` default from `300 s` to `60 s`. |
| [`0166`](patches/0166-dsv41-0166-plain-bf16-shared-plan.patch) | `#160` ([PR `#357`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/357)) | Opt-in `TF_DSV41_PLAIN_BF16_SHARED_PLAN=1` (`SHARED_BF16_PLAN=1`, default `0`): pins a single `splitK=1` 2-row cuBLASLt heuristic across `m<=16` (validated via `cublasLtMatmulAlgoCheck`), eliminating `646/646` row-0 BF16 bit diffs across all 5 `.plain` projections on NVIDIA GB10 (`sm_121`). |
| [`0167`](patches/0167-dsv41-0167-certified-head-screen.patch) | [PR `#361`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/361) / [`TensorFold#11924`](https://github.com/ashhart/TensorFold/issues/11924#issuecomment-8129208095) | Opt-in `TF_DSV41_HEAD_SCREEN=0|4|5` (`HEAD_SCREEN`): `0-ULP` certified 4-bit/5-bit GS=64 coalesced TC shadow LM-head screen (`head_screen.cu` + `head_screen.zig`) for unmasked greedy and exact `min_p` with Higham outward-rounded bounds & fail-closed dense fallback (`2.88×–3.05×` 4-bit, `2.22×–2.50×` 5-bit on GB10 `sm_121`, `0` register spills, `0 errors` `compute-sanitizer`). |
| [`0168`](patches/0168-dsv41-0168-dense-gb10-k12.patch) | [PR `#362`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/362) | Unlocks `dense_gb10` 8-warp split-K (`WK=8`) in `block.zig` for `6.0 bpw` (`k2=12`) dense EXL3 `mul1` projections (all `k2=12` `WK=8` kernels already compiled in `dense3.cu`/`lin2.cu`): cuts High-IQ step latency `39.14 → 38.40 ms/rnd` (`greedy_prose_ru 74.76 → 79.55 tok/s`, TTFT `-5.5%`), zero-op on `5.0 bpw` checkpoints. |
| [`0169`](patches/0169-dsv41-0169-dspine2-b8.patch) | [`DSpine2-b8`](https://huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8) | Native TensorFold v3 port of Tencent's parallel 3-pillar `DSpine2-b8` drafter (`[21,37,38,39]` taps, MXFP4 tail, CUDA graphs, `dev_overlap`, `W=5`/`W=8` via `DSPINE2_DIR`, `6.8–7.1 ms` pass, `4.48 GiB/rank`). |
| [`0170`](patches/0170-dsv41-0170-loop-lora-cd-halt.patch) | [`0xMagnus Looped v2`](https://huggingface.co/0xMagnus/Looped-DeepSeek-V4.1-Flash-1214) | Full native TensorFold recurrent-depth adaptive compute port (`11` CUDA kernels in `glue.cu`, `57.8 MiB` weights + `83.0 MiB` ws/rank): `L24..35` 3-pass core + `L36..39` coda `r=24` 7-site `LoopLoRA`, pre-folded 14-tensor `horizon_cond`, branchless **L35 `halt_head`** (`τ=0.50`), **`LoopCD-Hidden`** (`ω=0.30`), unified `p0→p1/p2` SWA KV mirroring, per-depth `T=1/2/3` `DSpine2-b8` calibration, and `<think>`→`FAST_T1` gearshift (`LOOP_MODE=effort_think`). |
| [`0170 (wo_a)`](patches/0170-dsv41-0170-loop-has-wo-a-fuse-woa.patch) | `fix_0169_loop_has_wo_a` | Companion fix on top of Looped v2: adds `Options.loop_has_wo_a` so 7-site `wo_a`-free adapters (`0xMagnus` v2) keep `attn → wo_a.xh` fused while keeping `0033` `wo_a → wo_b.xh` rotation gated on `!e.loop_lora` so `wo_b` LoRA receives unrotated BF16 `L.oa`. |
| [`0171`](patches/0171-dsv41-0171-engram-reader-off-the-plan-cpu.patch) | `#368` (CPU-19 Engram fix) | Adds `plan_cpu.zig` and moves Engram reader/gate threads off the pinned plan CPU (`TF_TP_PLAN_PIN`, e.g. CPU 19) onto remaining fast high-capacity P-cores (avoiding the RoCE proxy CPU), preventing Engram I/O stalls behind the plan thread. |
| [`0172`](patches/0172-dsv41-0172-plain-bf16-shared-plan.patch) | `#357` / `#160` (`SHARED_BF16_PLAN`) | Rebased opt-in `TF_DSV41_PLAIN_BF16_SHARED_PLAN=1` (`SHARED_BF16_PLAN=1`, default `0`) for the `0170+` Looped v2 stack: reuses a single `splitK=1` 2-row cuBLASLt heuristic across `m<=16` with best-effort per-shape `cublasLtMatmulAlgoCheck` fallback to the stock heuristic (supersedes `0166` on `0170+`). |
| [`0173`](patches/0173-dsv41-0173-mhc-stores.patch) | `#370` (`PF_MHC_STORES`) | Opt-in `TF_DSV41_PF_MHC_STORES=1` (`PF_MHC_STORES=1`, default `0`): writes `mhc_pf.cu` prefill partials with 16-byte vectorized stores wherever aligned. |
| [`0174`](patches/0174-dsv41-0174-gap-host-work.patch) | `#365` (`GAP=1`) | Opt-in `TF_DSV41_GAP=0\|1\|count,collect,head,shared_keep,spec_warm` (`GAP=1`, default `0`, must match on every rank): overlaps inter-round host work while the GPU pass is already running, eliminating host-gap bubbles between speculative rounds. |
| [`0175`](patches/0175-dsv41-0175-topk-draft-choose.patch) | `#371` (`DRAFT_TOPK` / `CHOOSE=par`) | Opt-in bit-exact sampling accelerators (must match on both ranks): `TF_DSV41_DRAFT_TOPK=1` draws from ranks' best `top_k` (`1..64`) without full-vocab sum/draw (replaying the old path on NaN/Inf), and `TF_DSV41_CHOOSE=par` shares verifier `vs_choose` FP64 work across 256 threads instead of 1 (same bits/tokens). |
| [`0176`](patches/0176-dsv41-0176-pack12.patch) | `#367` (`PACK12`) | Opt-in `TF_DSV41_PACK12=0\|off\|router\|mhc\|both` (`PACK12`, default `off`, must match on both ranks): bit-exact 12-bit packing for router gates and/or mHC mixers on decode windows `≤16` rows (`~0.76×` bytes read, `~183 MiB/rank` with `both`, escape values stored beside codes, verified by GPU readback at boot). |
| [`0177`](patches/0177-dsv41-0177-top-cache-stream-direct.patch) | `#351` (`TOP_CACHE` / `STREAM_DIRECT`) | Opt-in `TF_DSV41_TOP_CACHE=1` (`TOP_CACHE=1`, 4,096-key shared-memory radix-select cache in `tf_dsv41_top_cached` for sparse attention top-K prefill) and `TF_DSV41_STREAM_DIRECT=1` (`STREAM_DIRECT=1`, direct split-512 stream scratch layout in `longpf.zig`). |

### Live `DSpine2-b8 v3 + 0xMagnus Looped v2` Verification (`0169–0170`, 2× DGX Spark)

Verified on `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-ablit-high-iq` (`1M` ctx, `PARALLEL=2`, `VISION=1`, `POOL_TOKENS=2097152`, `GRAPHS_MAX=48`, `LOOP_MODE=effort_think`, `LOOP_HIGH=3`, `LOOP_HALT_TAU=0.50`, `LOOP_CD_OMEGA=0.30`, `TOOL_GRAMMAR=0`):

| Check / Suite | Stock `T=1` + `DSpine2-b8` | **`0xMagnus Looped v2` (`T=3→FAST_T1`) + `DSpine2-b8`** |
|---|---|---|
| **GB10 CUDA kernels vs PyTorch** | — | `halt_head`, `mask_rows`, `swa_mirror`: **`0-ULP` (`0.0`)**; `entry+horizon`: `≤1 BF16 ULP` |
| **Gate 0B (`LOOP_ZERO=1`, `T=3`)** | reference | **`0-ULP` bit-exact** (`nothink_math` `256` tok + `think_logic` `430` tok) |
| **4-Part Stress Gate** | — | **`4/4` PASS** (`C=2` mixed-effort `low`+`high`, 3-turn SWA mirror, DSML tools, uncensored kernel SLUB UAF) |
| **Standard 10-Problem Suite** | `10/10` PASS (`14,036` tok) | **`10/10` PASS** (`13,696` tok — `-58%` tok on `min_window_subseq`, `-20%` on `math_aime1`) |
| **Hard 8-Problem Olympiad/Crypto/DP** | `8/8` PASS (`medium`→`T=1`: **`73.2 tok/s`**) | **`8/8` PASS** (fewer thinking tokens on `6/6` math tasks: `markov` `-32%`, `sum_mod1000` `-24%`) |
| **Decode speed (`<think>` / `FAST_T1` answer)** | `71.2–73.3` / `101.4–102.7 tok/s` | **`47.4–48.8`** (pk `55.2`) / **`99.2–109.2 tok/s`** (pk **`174.05 tok/s`**) |
| **Free RAM after full graph warmup** | `6.7` / `6.1 GiB` | **`7.0 / 6.6 GiB`** (`4K`-tuned, `0` warnings, `3,411 tok/s` cold `PF_4K`, `41.6 s` warm boot) |

### Live `dsv41-deep` Test-Time Scaling + Execution-in-the-Loop A/B (`tools/dsv41_deep_proxy.py` `v2.1+`)

Same 4 hard prompts evaluated on the live 2× DGX Spark `DSpine2-b8 v3 + Looped v2` cluster (`dsv41-fast` direct vs `dsv41-deep` `N=3` fast `T=1` drafts + Docker `--network none` verify + `Looped v2 T=3` synthesis vs `dsv41-max` `N=4` + Docker verify + Critic + `Looped v2` synthesis):

| Task | Verifier | `dsv41-fast` (direct) | **`dsv41-deep` (`N=3` + Docker)** | **`dsv41-max` (`N=4` + Critic + Docker)** |
|---|---|---|---|---|
| **T1** Combinatorics (`len=12`, no `'111'`, even `#1s`, `=853`) | Exact numeric | FAIL (`36.1 s`) | **PASS** (`94.4 s`, `got=853`) | **PASS** (`173.9 s`, `got=853`) |
| **T2** C++20 Lock-Free SPSC Ring (`g++ -std=c++20 -O2 -pthread`) | Docker compile+run | FAIL (`41.3 s`) | **PASS** (`145.9 s`, `C1/C2/C3 cpp:PASS`, `SPSC_OK`) | **PASS** (`260.4 s`, caught `C2=cpp:FAIL` → `SPSC_OK`) |
| **T3** Python `min_rooms_with_cooldown` (10 edge tests) | Docker exec | FAIL (`35.5 s`) | **PASS** (`127.0 s`, `C1/C2/C3 py:PASS`, `10/10`) | **PASS** (`235.2 s`, `C1..C4 py:PASS`, `10/10`) |
| **T4** AppSec Triage (3 real vulns + 1 parameterized-SQL FP trap) | Strict JSON | **PASS** (`12.6 s`) | **PASS** (`124.0 s`) | **PASS** (`136.3 s`) |
| **Total** | | **`1/4` (`25%`) · avg `31.4 s`** | **`4/4` (`100%`) · avg `122.8 s`** | **`4/4` (`100%`) · avg `201.4 s`** |

### Expanded Engram / KV Cache Math (`configs/local.sh.v161-full-iq-example`)

TensorFold's Engram LRU `RecordMap` uses power-of-two bucket capacities and resizes at a **`0.7`** load factor:
- For a **`4M`-slot (`4,194,304`)** table, the `70%` threshold is **`0.7 × 4,194,304 = 2,936,012.8`**.
- Setting the non-power-of-2 sweet spot **`ENGRAM_CACHE=2936000`** (or **`2930000`** to keep `6,012` slots of margin so an in-flight batch at full cache never doubles `RecordMap` to `8M`) stays **below `0.7 × 4M`**, fitting inside the **same `4M`-slot hash table** as `2M` (`2,097,152`) without doubling to `8M` slots — delivering **`2.80×` cached Engram rows vs `1M` (`1,048,576`)** (`+40%` vs `2M`) for only **`+1.00 GiB/rank`**. Across `7+ hours` of continuous serving (`902K` prompt tokens including `128K` + `256K`), total `io_uring O_DIRECT` Engram NVMe reads were just `2.8–4.0 GiB` with only `2` head / `1` worker slow-gate warnings.
- Paired with **`POOL_TOKENS=2097152`** (`2×1M` shared FP8 MLA KV pool, `3.50 GiB/rank`), **`GRAPHS_MAX=96`** (`78/96` held at `50K`, `110` split graphs held at `256K`, **`0` graph evictions**), **`PROGRAMS_MAX=192`** (`2 × GRAPHS_MAX`), **`SESSION_RAM_MIB=1024`** (`1 GiB` hot RAM prefix cache on rank 0), and **`SESSION_DISK_KEEP=4`** (`4` NVMe-persisted sessions protected by `0163`).

### Live 2× DGX Spark Verification (`benchmarks/verify_v161_stack.py` + `128K–256K` Stress)

Both waves run Full-IQ (`EXPERT_TOPP=` empty, `DS_EXPERT_TOPP=0.85 MODE=1`, `ENGRAM_X8=1`, `ROUTER_EXACT=1`, `TOOL_GRAMMAR=1`, `TOOL_NONE_GRAMMAR=1`, `VISION=1`). Wave 2 passed **`17/17` cluster health checks** with **`0` fatal/error lines** across head, worker, and vision containers and **`0` CUDA graph evictions** through `256K` context:

| Check / Metric | Wave 1 (`0001–0162`, Full-IQ · `1M` Engram / `1.5M` KV / `G=48`) | **Wave 2 (`0001–0165`, Full-IQ · `2.936M` Engram / `2M` KV / `G=96`)** |
|---|---|---|
| **Boot load time** | `74.2 s` | **`50.3 s`** (`66 s` cluster ready) |
| **`#329` `TOOL_GRAMMAR=1` auto mode** | **PASS** (`strict`, streaming `non-strict`, `thinking`, free prose) | **PASS** (`strict`, streaming, `think`, prose; `0` DSML leaks) |
| **`#336` `tool_choice: "none"` (`5` seeds × thinking ON/OFF)** | **`10/10` PASS** (`0` empty, `0` tool_calls, `0` DSML leaks) | **PASS (`10/10`)** (`0` empty, `0` tool calls, `0` leaks) |
| **`#345` `minLength`/`maxLength` + custom `format`** | **PASS** (`required` + `auto`, HTTP `200`) | **PASS** (`required` + `auto`, HTTP `200`) |
| **`#346/#348` `calib meta.comm`** | **PASS** (`"roce"`) | **PASS** (`meta.comm = "roce"`) |
| **Greedy prose (`T=0`, `256` tok, Full-IQ)** | `67.01 tok/s` (`0.202 s` TTFT) | **`67.28 tok/s`** (`0.226 s` TTFT) |
| **Fresh code (`T=0`, `384` tok, Full-IQ)** | `100.62 tok/s` (`0.214 s` TTFT) | **`101.29 tok/s`** (`0.231 s` TTFT) |
| **`#338` JsonCopy `write_file` (`128`-line Python)** | `206.66 tok/s` decode (`178.96` e2e, `128/128` exact) | **`208.88 tok/s`** (`180.78` e2e, `128/128` exact) |
| **`~50K` cold prefill (`49,161 tok`, `3/3` needles)** | `3,666.9 tok/s` (`13.41 s`, `3/3` needles) | **`3,649.6 tok/s`** (`13.47 s`, `3/3` needles) |
| **`~50K` warm `prompt_memo` (`VISION=1`)** | `0.350 s` prefill (`0.414 s` TTFT, `99.87%` cached) | **`0.353 s`** (`0.369 s` TTFT, `99.87%` hit) |
| **`128K` cold prefill (`128,259 tok`, `3/3` needles) & warm** | — | **`3,658.7 tok/s`** (`35.06 s`) · warm **`0.494 s`** TTFT (`99.77%`) · decode **`65.04`** cold / **`107.34 tok/s`** warm |
| **`256K` cold prefill (`256,893 tok`, `3/3` needles) & warm** | — | **`3,476.8 tok/s`** (`73.89 s`) · warm **`0.464 s`** TTFT (`99.93%`) · decode **`78.90`** cold / **`104.13 tok/s`** warm |
| **`MemAvailable` head (`50K` / `256K` peak min)** | `10.17 → 7.57 GiB` (`50K`) | **`7.06 GiB`** (`50K`) · **`6.24 GiB`** (`256K` min; `0` graph evicts) |
| **`MemAvailable` worker (`50K` / `256K` peak min)** | `8.65 → 5.80 GiB` (`50K`) | **`4.89 GiB`** (`50K`) · **`4.52 GiB`** (`256K` min; `0` graph evicts) |

Reproduce on any 2× DGX Spark cluster with zero external dependencies (Python 3 stdlib only):

```bash
python3 benchmarks/verify_v161_stack.py \
  --base-url http://127.0.0.1:8888/v1 \
  --model DeepSeek-V4.1-Flash-1214 \
  --worker user@10.0.0.2
```

---

## 1. EXL3 `drowzeys λ=3.5` Evaluation Results (2× DGX Spark)

- **All-in-One ready-to-run EXL3 `2.9bpw-Ablit-High-IQ` checkpoint (`200 GiB`, zero grafting):** [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit-High-IQ`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit-High-IQ)
- **Ready-to-run full EXL3 `2.9bpw-Ablit` checkpoint (`199 GiB`):** [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Ablit)
- **Pre-quantized overlay (`651 MB`, `gated: auto`):** [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit) · Upstream PR: [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo#1`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo/discussions/1)
- **Public benchmark dataset:** [`zerozik/dsv41-1214-dgx-spark-benchmarks`](https://huggingface.co/datasets/zerozik/dsv41-1214-dgx-spark-benchmarks)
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

## 2. Engine Patches (`0111–0114`, `0095`/`0083` Shipped Upstream)

### A. Native FP8 MoE Prefill + BF16 `down2` + TC Router + Persistent 4K Workspace (`0111` + `0112`, [MiaAI-Lab #257](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/257))

While `0026-pfdense-fp8-qmma-mul1.patch` (`PF_DENSE_FP8=1`) accelerated dense backbone projections with FP8 `QMMA.16832`, routed MoE prefill (`x3gm`) stayed on FP16 `mma16816`. Because `1214` uses half-bit EXL3 widths (`K2=5`, `K2=6`, `K2=8`, `K2=10`) including mixed layers `L0–L2`, legacy integer-width FP8 MoE kernels cannot apply directly.

[`patches/0119-dsv41-0119-x3gm-fp8-qmma.patch`](patches/0119-dsv41-0119-x3gm-fp8-qmma.patch) adds opt-in (`TF_DSV41_PF_MOE_FP8=1`, default `0`) native `sm_89+`/`sm_121` FP8 E4M3 routed MoE kernels (`dsv41_x3gm_fp8`) covering all 7 half-bit EXL3 widths `K2 ∈ {3, 4, 5, 6, 7, 8, 10}` dynamically per expert:
- **Zero extra VRAM for `xg/xu`:** `tf_x3gm_rot_quant_e4m3_{bf16,f16}` fuses Hadamard rotation with `k16`-permuted E4M3 quantization and packs per-row FP32 scales in-place inside the existing FP16 `s.ex.z` buffer (halving `rot` DRAM writes & `gateup2` activation reads).
- **Stream-safe `down2` scratch:** reuses `Kernels.pfd_fp8_scratch.acquire()` `Lease` from `0095` (freed in `Kernels.deinit()`, safe under `PF_TBO=1`, zero new allocators).
- **Strict env & single source of truth:** `TF_DSV41_PF_MOE_FP8` is validated via `sys.environment.read(bool)` and gated on `TF_DSV41_GM_V2 != 0` at module load; `o.f.gm_fp8 != null` is the single thread-safe dispatch predicate.
- **Standalone GB10 parity across all 7 widths `K2 ∈ {3,4,5,6,7,8,10}`:** `cos = 0.9986` (`gu64`/`gu128`), `cos = 0.9993` (`dn64`), `cos = 0.9979` (E2E), `bad = 0`.

**Live 2× DGX Spark A/B (`TF_DSV41_PROFILE`, identical `v1.4.3` build, `PF_4K=1 + GM_GU2=1`, 0 fallbacks):**

| Kernel / Metric | `PF_MOE_FP8=0` (FP16 `x3gm v3`) | `PF_MOE_FP8=1` (`0111` FP8) | Delta |
|---|---:|---:|---:|
| `tf_dsv41_x3gm_v1.gateup2` | `54.13 ms/1K` (`8.73 ms/call`) | **`40.59 ms/1K`** (`6.78 ms/call`) | **`-25.0%`** (`-13.54 ms/1K`) |
| `tf_dsv41_x3gm_v1.rot` | `12.43 ms/1K` (`2.01 ms/call`) | **`6.77 ms/1K`** (`1.13 ms/call`) | **`-45.5%`** (`-5.66 ms/1K`) |
| `tf_dsv41_x3gm_v1.down2` | `31.45 ms/1K` (`5.07 ms/call`) | **`30.66 ms/1K`** (`5.12 ms/call`) | **`-2.5%`** (`-0.78 ms/1K`) |
| **Pure GPU prefill throughput** | `311.1 ms/1K` (`3,215 tok/s`) | **`291.1 ms/1K` (`3,435 tok/s`)** | **`+7.0%`** (`-19.98 ms/1K`) |
| **Live 53.9K / 66.7K cold prefill** | `3,230–3,245 tok/s` | **`3,370–3,428 tok/s`** (`~3,493` pure GPU) | **`+6.0%` wall** |
| **Live 110.1K cold prefill** | `2,918–3,039 tok/s` | **`3,254 tok/s`** (`33.82 s`) | **`+7–11%`** |
| **Intelligence Gate (`quality_gate_1214` + needles)** | PASS | **100% PASS** (`5/5` math, `code_exec`, `toolcheck`, `anthropiccheck`, `32K/50K/62K/102K/125K` needles, `session_marks`) | Zero degradation |
| **`C=1` decode (`prose` / `code` / `pred_copy`)** | `59.8` / `93.1` / `12.6` | **`60.8` / `92.7` / `174.7 tok/s`** (`178–184` copy-edit) | Zero regression |

Adding [`patches/0120-dsv41-0120-pf-bf16y-router-tc-ws-keep.patch`](patches/0120-dsv41-0120-pf-bf16y-router-tc-ws-keep.patch) (`PF_MOE_BF16_Y=1`, `PF_ROUTER_TC=1`, `PF_WS_KEEP=1`) eliminates the FP32→BF16 `down2` conversion overhead, moves the prefill MoE router onto Tensor Cores, and keeps the 4K workspace resident — lifting `50.5K` cold prefill to **`3,581–3,636 tok/s`** (`13.89 s`, **`+22.0%`** vs `v1.4.2`) and `122.4K` cold prefill to **`3,334 tok/s`** (`36.71 s`, `3/3` needles).

### A2. `C=1` Decode Turbo, DSML Orphan Recovery, FP8 Engram & Bit-Exact CUDA Kernels (`0113` + `0114`, [MiaAI-Lab #262](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/262), [MiaAI-Lab #263](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/263))

- **`0113` ([`patches/0121-dsv41-0121-c1-decode-turbo-and-dsml-fix.patch`](patches/0121-dsv41-0121-c1-decode-turbo-and-dsml-fix.patch)):** Decode/verify kernel micro-optimizations + whole/streaming DSML recovery when DeepSeek-V4.1 emits a self-aborted orphan parameter opener (e.g. `<｜DSML｜ parameter name<|/dev/null>`) before valid parameters (upstreamed as [TensorFold #10346](https://github.com/ashhart/TensorFold/pull/10346), `170/170` Zig 0.17.0 tests PASS).
- **`0114` ([`patches/0122-dsv41-0122-fp8-engram-wkv-and-cuda-fusedec-rotin.patch`](patches/0122-dsv41-0122-fp8-engram-wkv-and-cuda-fusedec-rotin.patch)):**
  - **Opt-in FP8 E4M3 Engram `W_K`/`W_V` (`ENGRAM_WKV_FP8=1`, default `0` / BF16):** Row-wise FP8 E4M3 quantization of Engram `W_K`/`W_V` (`L1`, `L15`) — **`-157.2 MB/rank`** active GPU RAM (`314.4 MB` total), **`1.97×–2.09×`** Engram decode (`639–681 → 324–345 µs/L`, `243 GB/s`, `cos_sim = 0.99964`) and **`1.58×–1.74×`** prefill (`-4.97 ms/2L`, `cos_sim = 0.99929`). Opt-in to match [TensorFold #10374](https://github.com/ashhart/TensorFold/pull/10374) and keep default builds bit-exact.
  - **Native CUDA `dsv41_engram_fuse_dec` (`CUDA_FUSE_DEC=1`, default ON):** **`5.77×`** warm (`72.9 → 12.6 µs`) / **`7.64×`** cold (`129.2 → 17.0 µs`), **`0` bit diffs** (**merged** upstream in [TensorFold #10373](https://github.com/ashhart/TensorFold/pull/10373) / `#10443`).
  - **100% bit-exact `x3seg.rot_in` + paired `router_group_rot`:** Branchless `bf16_sq_f64` (`0` mismatches across all `65,536` BF16 values, **`1.78×–2.10×`** warm / **`1.52×–1.68×`** cold, `39` regs unchanged -> [TensorFold #10347](https://github.com/ashhart/TensorFold/pull/10347)) and paired `suh0`/`suh1` rotation per warp (**`50%` fewer CTAs**, **`1.16×–1.20×`** warm -> [TensorFold #10348](https://github.com/ashhart/TensorFold/pull/10348)).
  - **End-to-end `calib-zig` verify latency (`R=1/2/3/4/6/8`):** dropped by **`-2.2` to `-2.6 ms`** (`20.54 / 25.08 / 27.93 / 31.12 / 38.00 / 44.60 ms`), `draft W=5 = 3.436 ms` (down from `3.80 ms` on `v1.4.2`).

**Live 2× DGX Spark Progression (`v1.4.2 → v1.4.5+0113 → v1.4.5+0114`, raw JSONs in [`benchmarks/results/`](benchmarks/results/)):**

| Category | Workload / Metric | `v1.4.2` (`595.112`) | `v1.4.5 + 0111–0113` | **`v1.4.5 + 0111–0114`** | Gain / Integrity |
|---|---|---:|---:|---:|---|
| 🚀 **Prefill** | **50.5K cold prefill** (`50,492 tok` + needle) | `2,980.3 tok/s` (`16.94 s`) | `3,581.1 tok/s` (`14.10 s`) | **`3,635.5 tok/s` (`13.89 s`)** | **`+22.0%`** vs `v1.4.2` |
| 🚀 **Prefill** | **50.5K warm prefix cache hit** | `0.512 s` | `0.363 s` | **`0.344 s`** (`50,480/50,516`) | **`-32.8%`** TTFT |
| 🚀 **Prefill** | **60.2K / 122.4K cold 3-needle prefill** | `~2,980 / ~3,039 tok/s` | — | **`3,528.6` / `3,333.6 tok/s`** | **3/3 PASS** · warm `0.634 / 0.699 s` |
| ✍️ **Prose** | **Controlled `T=1.0` `thinking=high` prose (5×768)** | — | `59.49 tok/s` mean | **`62.71 tok/s`** (peak **`67.15`**) | **`+5.4%`** · `-8.5%` ms/round |
| ✍️ **Prose** | **Controlled `T=0.0` RU technical prose (512)** | — | `78.57 tok/s` | **`82.64 tok/s`** | **`+5.2%`** · `0.191 s` TTFT |
| ✍️ **Prose** | **Greedy prose (`T=0.0`, 512 tok)** | `71.40 tok/s` | `68.79 tok/s` | **`72.00 tok/s`** | **`+4.7%`** vs `0113` · `dup8 = 0.0` |
| 💻 **Code** | **Fresh code (`T=0.0`, 768 tok) / `code_exec`** | `120.47` / `124.6 tok/s` | `113.08` / `122.2 tok/s` | **`118.14` / `127.7 tok/s`** | **`+4.5%`** vs `0113` · **PASS** |
| 💻 **Code** | **Agentic history code edit (`T=0.0`)** | `189.49 tok/s` | `189.95 tok/s` | **`193.91 tok/s`** | **`+2.3%`** (record) |
| 💻 **Code** | **OpenAI `prediction` code edit (`T=0.0`)** | `209.79 tok/s` | `212.92 tok/s` | **`215.36 tok/s`** | **`+2.7%`** (record) |
| ⚡ **Latency** | **`calib-zig` verify `R=1/3/4/6` · draft `W=5`** | `21.2/29.2/32.5/39.7` · `3.80 ms` | `21.3/28.9/32.0/39.2` · `3.67 ms` | **`20.54/27.93/31.12/38.00`** · **`3.44 ms`** | **`-2.2..-2.6 ms`** vs `0112` |
| 🧠 **RAM** | **Active GPU RAM (`Engram W_K/W_V`)** | `314.4 MB/rank` (BF16) | `314.4 MB/rank` | **`157.2 MB/rank` (FP8 E4M3)** | **`-314.4 MB` cluster** |
| ✅ **Gate** | **Intelligence Gate (`quality_gate_1214`)** | 100% PASS | 100% PASS | **100% PASS** | `5/5` math · `32K` `7.61 s` · `toolcheck` · `anthropiccheck` |


### A3. `MiaAI-Lab v1.5.2` + `0119–0122` Memory Reclaim & Full-Cache Tuning (`2×1M` KV Pool, `4×` Engram LRU, `0` Graph Evictions)

Zero-rebuild upgrade onto **`MiaAI-Lab v1.5.2`** (`f8a3630`: `ARENA=pack` 3,074 boot buffers in 1 contiguous mapping, `EX_STACKS=1` `-0.55 GiB`, `STREAM_LAZY=1`, NCCL `8` IB conns vs `128`, `ENGINE_MALLOC_TUNING=1`, `#284` streaming vision upload + `60 s` idle unload) paired with `0119–0122`:

| Metric / Setting | `v1.4.5 + 0114` (`1.5M` pool) | `v1.5.2 + 0119–0122` (`1.5M` pool, `G=48`) | **`v1.5.2 + 0119–0122` Tuned (`2×1M` pool, `2M` Engram, `G=96`)** |
|---|---:|---:|---:|
| **Cold boot time** | `419.5 s` | `306.8 s` (`-26.9%`) | **`303.6 s` (`-27.6%`)** |
| **Free RAM at boot (head / worker)** | `4.9 / 4.2 GiB` | **`11.4 / 10.0 GiB`** | **`10.6 / 9.2 GiB`** (full `2×1M` pool + `2M` Engram) |
| **Free RAM under `50.5K` load (`PF_WS_KEEP=1`)** | `3.9 / 5.0 GiB` | **`8.4 / 7.9 GiB`** | **`7.5 / 6.4 GiB`** (`+4.0 GiB` above `FLOOR_GIB`) |
| **CUDA graph captures / evictions** | `92` / churn | `66` / evictions @ `48` | **`50` / `0` evictions** (`GRAPHS_MAX=96`) |
| **50.5K cold prefill** (`needle=PASS`) | `3,635.5 tok/s` (`13.89 s`) | `3,705.7 tok/s` (`13.63 s`) | **`3,714.8 tok/s` (`13.59 s`)** (`3,726.7` peak on `v1.5.1+`) |
| **Greedy prose (`T=0`) / RU `T=1` / RU `T=0`** | `72.00` / `75.81` / `82.64` | `72.39` / `76.13` / `82.13` | **`71.72` / `77.84` / `81.53 tok/s`** (`sha=743ca474ba972401` bit-exact) |
| **History edit / OpenAI `prediction` edit** | `193.91` / `215.36 tok/s` | `193.22` / `214.92 tok/s` | **`192.19` / `214.12 tok/s`** |
| **Intelligence Gate (`5/5` math, `code_exec`, `tool_call`, `dup8=0.0`)** | **100% PASS** | **100% PASS** | **100% PASS** |

**Standalone GB10 (`sm_121`) Kernel Microbenchmarks (`0119–0122`):**

| Patch | Kernel (`sm_121`, 48 SMs) | Regime | Baseline | **Patched** | **Speedup** | Exactness / Parity |
|---|---|---|---:|---:|---:|---|
| `0114b` | `dsv41_engram_fuse_dec` (CUDA vs Triton) | Decode cold / warm (`R=4`) | `129.2` / `72.9 µs` | **`17.0` / `12.6 µs`** | **`7.64×` / `5.77×`** | **`0` bit diffs** (`65` regs, `0` spills) |
| `0114b` | `x3seg.rot_in` (`RMS_FOLD`, `bf16_sq_f64`) | Decode warm (`R=3 / 6`) | `10.94` / `15.16 µs` | **`6.15` / `7.22 µs`** | **`1.78×` / `2.10×`** | **`0/65,536` BF16 diffs** (`39` regs) |
| `0114a` | `engram_wkv_fp8` (`N=12800, K=6144`) | Decode cold (`R=1 / 4`) | `639` / `681 µs/L` | **`323.7` / `325.8 µs/L`** | **`1.97×` / `2.09×`** | `cos = 0.99964` · `243 GB/s` · `-314 MB` |
| `0113` | `router_gemv` (`40` cold layers) | Decode (`R=3 / 6`) | `38.51` / `50.73 µs/L` | **`24.12` / `26.50 µs/L`** | **`1.60×` / `1.91×`** | **`0` bit / pick diffs** |
| `0111` | `x3gm.rot` + `x3gm.gateup2` (`QMMA.16832`) | Prefill 4K (`7` `K2` widths) | `12.43` / `54.13 ms/1K` | **`6.77` / `40.59 ms/1K`** | **`1.84×` / `1.33×`** | `cos = 0.9986` (`0 B` extra `xg/xu`) |
| `0114a` | `engram_wkv_fp8_qmma` (`QMMA.16832`) | Prefill (`R=64 / 4096`) | `766.6` / `6,776 µs/L` | **`441.3` / `4,294 µs/L`** | **`1.74×` / `1.58×`** | `cos = 0.99929` (`-4.97 ms/2L`) |
| `0114b` | `router_group_rot` (paired `suh0`/`suh1`) | Decode (`R=3` warm / `R=6` cold) | `3.08` / `15.07 µs` | **`2.57` / `13.90 µs`** | **`1.20×` / `1.08×`** | **`0` bit diffs** (`-50%` CTAs) |

### B. Per-Stream `pfd_fp8_scratch` Under `PF_TBO=1` (`0095` Shipped in `v1.4.3` / `0094` PR `#236`)

During A/B prefill testing, `PF_TBO=1` (two-batch overlap) with `PF_DENSE_FP8=1` (default) consistently corrupted 50.5K prefill KV caches into `<｜begin▁of▁sentence｜>` token-0 loops:

- **Root cause:** upstream `0026-pfdense-fp8-qmma-mul1.patch` allocated a single global `pfd_fp8_scratch.buf` shared across all CUDA streams (and freed it without `s.synchronize()` when growing past 16 MiB). Under `PF_TBO=1`, micro-batch A (`main` stream) and micro-batch B (`side` stream) concurrently overwrote each other's FP8 activation/scale scratch mid-GEMM.
- **Causal proof:** disabling `PF_DENSE_FP8=0` immediately restored `needle=PASS`; replacing the global scratch with an 8-slot per-stream table + stream-sync-before-free ([`patches/0094-dsv41-0094-per-stream-pfd-fp8-scratch.patch`](patches/0094-dsv41-0094-per-stream-pfd-fp8-scratch.patch), [MiaAI-Lab PR #236](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/236)) restored **`100% PASS`** on both **50.5K** (`2,876 tok/s`) and **103K 3-needle** (`2,812 tok/s`, `3/3` needles verbatim).
- **Important benchmark finding:** once uncorrupted MoE routing is restored, `PF_TBO=1` (`2,876 tok/s`) is slower than `PF_4K=1 + GM_GU2=1` (**`3,182 tok/s`**, **`+10.7%` faster**), so our winning `local.sh` uses `PF_4K=1 + GM_GU2=1` while `0094` makes `PF_TBO=1` safe whenever opted in.

### C. RoCE First-Prefill `PoolExhausted` on Skewed Boots (`0083` in `v1.4.1+` / `0079` for `v1.4`)

Fixed [MiaAI-Lab #158](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/158) (first-request `operation 7 failed (PoolExhausted)` on `COMM_BACKEND=roce` when ranks boot >120 s apart):

- **Root cause:** `sg.Sessions.init()` and `dspark_dev.initFull()` issued 4-byte RoCE `Agreement` collectives **before** `comm.barrier()`, tripping `tp_roce`'s 120 s GPU spin timeout and poisoning `a.state[2] = 1`; `Agreement` never called `comm.check()`, so `pool_growth.reserve()` downloaded `[0, 0]` and misreported `PoolExhausted`.
- **Status:** **Included in `MiaAI-Lab v1.4.1+`** as `0083-dsv41-0083-roce-boot-barrier-and-agreement-check.patch` (backport [`patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch`](patches/0079-dsv41-0079-roce-boot-barrier-and-agreement-check.patch) kept for older `v1.4` installs). Independently verified on a second 2× OEM DGX Spark pair by `@Majestic81` ([TensorFold #8461](https://github.com/ashhart/TensorFold/pull/8461)): `56.63 tok/s` `C=1` / `120.81 tok/s` `C=4` on RoCE (vs `32.7 / 56.2` on NCCL), 72-request agentic run with **0 failures**.

---

## 3. 2× DGX Spark (`GB10`) C=1 100% Lossless Speed Benchmarks (`v1.4.1 / v1.4.2`)

All numbers measured on **2× NVIDIA DGX Spark (`GB10`, `sm_121`, dual-rail 200GbE CX7 RoCEv2)**, `CONTEXT=1048576`, `VISION=1`, using [`benchmarks/perf_intel_bench.py`](benchmarks/perf_intel_bench.py) (full CUDA-graph warmup pass followed by timed SSE run + mandatory Intelligence Gate) and [`benchmarks/stress_100k_needle.py`](benchmarks/stress_100k_needle.py).

### Winning Lossless Configuration (`configs/local.sh.c1-lossless-example`)
- **Base `v1.4.1+` Turbo:** `PARALLEL=2`, `SESSION_SLOTS=1`, `SESSION_RAM_MIB=512`, `POOL_TOKENS=1572864`, `MEMGUARD_GIB=2.0`, `EMC=0`, `EXPERT_TOPP=0.85`, `MHC_PROJ_MIN_ROWS=2`, `DSPARK_NARROW=0`, `DSPARK_FORCE_W=5`, `ROCE_CPU=18`, `COEF_LATE=1`, `LIN2_CLUSTER=1`
- **Verified `v1.4.1 / v1.4.2` A/B Winners:**
  - `HYBRID_SPARK=1` — 32-row copy-drafting + Cohere logistic prior + Contains tail (`+4–16%` math reasoning, `+5%` `code_exec`)
  - `LOOKUP_MIN=3` — 3-token suffix lookup trigger (`+3%` OpenAI `prediction` copy-edit & greedy prose)
  - `ROCE_BLOCKS=8` + `L2PF_O_NO_IX=1` — 8-block RoCE allreduce + skip O-proj indexer L2 prefetch (`+2.5%` prose `T=0/1`)
  - `DENSE_PDL=1` — Blackwell `sm_121` Programmatic Dependent Launch (`+5 tok/s` `pred_edit`, `+2 tok/s` `history_edit` / `code_exec`)
  - `PF_4K=1` + `PF_WS_SHARE=1` + `GM_GU2=1` + `PREFILL_PIECES=0` — 4096-row prefill tiles + 128-member `x3gm` GU2 gate/up (`+11.3%` on 50.5K prefill, `3,039 tok/s` on 103K prefill)

### Before → After Verified Speeds (`C=1`, `INTEL_GATE = 100% PASS`)

| Workload / Metric | Old `0074` Baseline | Stock `v1.4.1` Base | **`v1.4.2 + 0094` (`595.112.07`, `local.sh.c1-lossless-example`)** | Gain vs Base |
|---|---:|---:|---:|---|
| **50.5K cold prefill** (`50,492 tok` + needle) | 3,002 tok/s (`16.82 s`) | 2,858 tok/s (`17.67 s`) | **3,010–3,182 tok/s (`15.83–16.78 s`)** | **up to `+11.3%`** vs `v1.4.1` |
| **103K cold prefill** (`103,043 tok`, 3 needles) | — | — | **3,039 tok/s (`33.91 s`, 3/3 needles)** | **`+8.1%`** vs `PF_TBO=1` (`2,812 tok/s`) |
| **50.5K / 103K warm prefix cache reuse** | — | 0.40 s (`99.9%` hit) | **0.346 s (50.5K) / 0.495 s (103K)** | **`~48–68×`** TTFT speedup |
| **Greedy prose (`T=0.0`, 512 tok)** | 68.14 tok/s | 68.93 tok/s | **71.6 tok/s srv** (`71.40` cli, `0.18 s` TTFT) | **`+5.1%`** vs `0074` (`+3.9%` vs `v1.4.1`) |
| **Sampled prose RU (`T=1.0`, 512 tok)** | 73.43 tok/s | 72.74 tok/s | **82.4 tok/s srv** (`81.12` cli) | **`+13.3%`** |
| **Fresh code generation (`T=0.0`, 768 tok)** | 116.18 tok/s | 117.75 tok/s | **120.5 tok/s** (`120.47` cli) | **`+3.7%`** |
| **Agentic history code edit (`T=0.0`, no `prediction`)** | 181.70 tok/s | 182.85 tok/s | **189.6 tok/s** (`189.49` cli) | **`+4.3%`** |
| **OpenAI `prediction` code edit (`T=0.0`, 733 tok)** | — | 204.22 tok/s | **216.8 tok/s srv** (`211.3` cli) | **`+6.2%`** |
| **Executable Python codegen (`IntervalMap` + tests)** | ~112 tok/s | ~114 tok/s | **124.6 tok/s** (`PASS`) | **`+11.2%`** |
| **Parallel tool calling (`2` tools strict JSON)** | — | ~120 tok/s | **130.1 tok/s** (`PASS`) | **`+8.4%`** |
| **Math / logic reasoning (`5/5`, `effort=low`)** | 5/5 PASS | 5/5 PASS | **5/5 PASS (`96–135 tok/s`)** | **`+7–19%`** |
| **`MemAvailable` & Swap (`121 GiB` symmetric)** | 4.13 GiB / — | 6.15 / 4.86 GiB | **5.0–7.2 / 5.9 GiB (`36 KiB` swap)** | **`+2.125 GiB`** worker RAM reclaimed |

> **Multi-user (`C≥2`) tip:** If you serve concurrent requests where decode latency during long prefill matters more than single-request prefill speed, keep `PREFILL_PIECES=1` and omit `PF_4K/GM_GU2` (`exp8` profile: `3,002 tok/s` 50.5K prefill, `189.5 tok/s` `history_edit`, `215.8 tok/s` `pred_edit`, `121.0` `code_exec`, `126.7` `tool_call`).

### Documented Negative Results (A/B Rejected on GB10)

| Knob Tested | Observed Impact | Why Rejected |
|---|---|---|
| `PF_TBO=1` (before `0094`) | **Corrupted 50.5K prefill** (`needle=False`, token-0 loop) | Multi-stream CUDA race in `0026`'s global `pfd_fp8_scratch` (fixed by `0094`) |
| `PF_TBO=1` (after `0094`) | `2,876 tok/s` (50.5K) / `2,812 tok/s` (103K), **PASS** | Uncorrupted `PF_TBO=1` is `-3.8%` vs 2K and `-9.6%` vs `PF_4K=1 + GM_GU2=1` |
| `PF_OVERLAP=2 + PF_OVERLAP_SITE=1` | `2,924 tok/s` vs `2,999 tok/s` (`-2.5%` prefill) | Net regression on 50.5K cold prefill |
| `HYBRID_MAX_ROWS=64` | `history_edit` dipped `185 → 181 tok/s`, `pred_edit` flat | Default `32`-row Hybrid Spark cap is the GB10 sweet spot |
| `DRAFT_TEMP_SCALE=0.85 + DRAFT_TEMP_ADAPT=1` | `prose_t1_ru` dipped `72.7 → 70.3 tok/s` | Hurt sampled prose throughput |
| `PARALLEL=1` | Disables `MARKOV_FP8` / `slot_drafts` | `sv.slot_drafts=false` when `slots == 1`; use `PARALLEL=2` |
| `EMC=1` | **`-9.1%` prose, `-15.3%` code** | Patch `0047` disables `MARKOV_FULL` + `MARKOV_FP8` under `EMC=1` |
| `EXPERT_TOPP=0.80` | Slower on `T=1.0` prose (`70.7` vs `72.4`) | Also failed 16K instruction-following test (`0.85` passes 100%) |
| `L2PF_PACE_GBPS=185` | **`-13%` on copy-draft** (`190 → 165 tok/s`) | `+15%` latency regression on 12–16-row verify; keep `150` |
| `DS_EXPERT_TOPP=0.78 MODE=3` | `0 ms` draft saving, `-5%` acceptance | Keep off |
| `MEMGUARD_GIB=2.5` (with 2M pool) | False `Exit 137` kill at `2461 MiB` | Align `MEMGUARD_GIB=2.0` with `FLOOR_HARD_GIB=2.0` |
| `SESSION_RAM_MIB=1024` *(on `v1.4.x` only)* | Dropped `v1.4.x` head `MemAvailable` to `3.82 GiB` | Superseded by **`v1.5.2`** memory reclaim (`ARENA=pack` + `EX_STACKS=1` + `STREAM_LAZY=1`): `v1.5.2` comfortably runs `SESSION_RAM_MIB=2048` + `POOL_TOKENS=2097152` + `ENGRAM_CACHE=2097152` with **`7.5 / 6.4 GiB`** free under load |
| Static 2D Tree Verify (`M=8..10` candidates) | **`-10` to `-14 tok/s`** regression (`0%`–`+1%` adaptive cap) | On 256-expert MoE GB10, each extra verify row adds `+2.8..3.7 ms` (linear verify curve `20.5 → 44.6 ms` for `R=1..8`), outweighing extra accepted tokens |

---

## 4. Upstream Contributions

| Repo | PR | Summary | Status |
|---|---|---|---|
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#263](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/263) | Patch `0122`: bit-exact CUDA `fuse_dec` (`5.8–7.6×`), `x3seg.rot_in` (`1.78–2.10×`), paired `router_group_rot` + opt-in FP8 E4M3 Engram `W_K`/`W_V` (`ENGRAM_WKV_FP8=1`, default `0`, `-157.2 MB/rank`, `2.0×`) | Open (`v1.5.2`-clean, `127/127` tests) |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#262](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/262) | Patch `0121`: `C=1` decode/verify turbo + DSML aborted orphan parameter opener recovery (merged cleanly onto `0116`) | Open (`v1.5.2`-clean, `127/127` tests) |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#257](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/257) | Patches `0119–0120`: opt-in FP8 `QMMA.16832` MoE prefill (`+11.7%` isolated) + BF16 `down2` + TC router + persistent 4K ws (`3,706–3,727 tok/s`, `+24–25%` combined); independently adopted & credited in PLI Labs [`DGX-MegaSpeed-Honeypot`](https://github.com/PLI-Labs/DGX-MegaSpeed-Honeypot) (`SparkIndex 77.2`) | **Shipped in `v1.6.0` (`0129–0130`)** |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#236](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/236) | Patch `0094`/`0095`: per-stream `PfdFp8Scratch` fixing `0026` multi-stream race under `PF_TBO=1` | **Shipped in `v1.4.3` (`0095`)** |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#200](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/200) | RoCE `#158` boot barrier & `Agreement` check | **Shipped in `v1.4.1` (`0083`)** |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#172](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/172) | Boot-safe `systemd/supervise.sh` wrapper | **Merged** |
| `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` | [#171](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/171) | Verified `C=1` lossless `local.sh.c1-example` & GB10 P-core docs | **Shipped in `v1.4.3`** |
| `ashhart/TensorFold` | [#10374](https://github.com/ashhart/TensorFold/pull/10374) | `dsv41-cuda`: opt-in FP8 E4M3 Engram `wkv` quantization + decode/`QMMA.16832` kernels (`-50%` VRAM, `2.0×` decode) | Open (`7/7` CI green, rebased on `main`) |
| `ashhart/TensorFold` | [#10373](https://github.com/ashhart/TensorFold/pull/10373) | `dsv41-cuda`: opt-in native CUDA Engram `_fuse_dec` epilogue (`0` BF16 bit diffs, `5.8–7.6×`, `361/361` tests) | **Merged** (via [#10443](https://github.com/ashhart/TensorFold/pull/10443)) |
| `ashhart/TensorFold` | [#10348](https://github.com/ashhart/TensorFold/pull/10348) | `dsv41(router_glue)`: pair gate/up rotations per warp to halve `router_group_rot` CTAs (`0` bit diffs) | **Merged** (via [#10437](https://github.com/ashhart/TensorFold/pull/10437)) |
| `ashhart/TensorFold` | [#10347](https://github.com/ashhart/TensorFold/pull/10347) | `exl3(x3seg)`: branchless bit-exact `bf16_sq_f64` & direct segment indexing (`1.78–2.10×`, `39` regs, `0` bit diffs) | **Merged** (via [#10435](https://github.com/ashhart/TensorFold/pull/10435)) |
| `ashhart/TensorFold` | [#10346](https://github.com/ashhart/TensorFold/pull/10346) | `server(dsml)`: recover invoke after aborted orphan parameter opener (`170/170` Zig 0.17.0 tests) | **Merged** (via [#10446](https://github.com/ashhart/TensorFold/pull/10446)) |
| `ashhart/TensorFold` | [#8461](https://github.com/ashhart/TensorFold/pull/8461) | RoCE boot barrier before session/draft collectives + `Agreement`/launch failure checks | **Merged** (2× OEM Spark verified) |
| `ashhart/TensorFold` | [#8395](https://github.com/ashhart/TensorFold/pull/8395) | `TF_TP_ROCE_CPU=auto` hybrid P-core selection (avoids `TF_TP_PLAN_PIN`) | **Merged** |
| `ashhart/TensorFold` | [#8410](https://github.com/ashhart/TensorFold/pull/8410) | `lanes(json_copy)`: strip consecutive tool line-number prefixes in lazy JSON shadow index | **Merged** (`f8934c62`) |
| `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo` | [PR #1](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo/discussions/1) | Pre-quantized EXL3 `5.0 bpw mul1` `651 MB` overlay + requantizer | Open |

---

## Credits & Attribution

- **[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** — 2× DGX Spark EXL3 `2.9bpw` checkpoint, TensorFold patches `0001–0093`, and recipe infrastructure.
- **[drowzeys](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo)** — `Keys 5120-d rank-1 λ=3.5` anchored `attn.wo_b` abliteration weights and methodology.
- **[turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)** — EXL3 `mul1` quantization kernels.
- **[ashhart/TensorFold](https://github.com/ashhart/TensorFold)** — Dual-Spark TP2 RoCEv2 inference engine.

## License

MIT — see [`LICENSE`](LICENSE). (Model weights remain governed by their respective upstream Hugging Face licenses/gates.)
