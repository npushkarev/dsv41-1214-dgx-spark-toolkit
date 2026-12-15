# DeepSeek-V4.1-Flash-1214 — 2× DGX Spark (`GB10`) Toolkit

Reproducible tools, verified **100% lossless single-stream (`C=1`) tuning**, an **automated quality gate**, and a **self-verifying MXFP8 → EXL3 `5.0 bpw mul1` abliteration requantizer** for running [DeepSeek-V4.1-Flash-1214](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`EXL3 v3 2.9bpw mul1`, 1M context, 2M KV pool, vision) on **2× NVIDIA DGX Spark (`GB10`)** over dual-rail 200GbE ConnectX-7 RoCEv2.

---

## What's Inside

| Path | Description |
|---|---|
| [`abliteration/quantize_drowzeys_exl3.py`](abliteration/quantize_drowzeys_exl3.py) | Requantizes [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo) (`L10..35 attn.wo_b`, OCP MXFP8 E4M3 + UE8M0 32×32) to `EXL3 5.0 bpw mul1` (`K=5`, `apply_out_scales=True`) in **94 s on 1× DGX Spark**, with built-in `rel_fro`, `roundtrip_nmse`, shape/dtype, and `mul1=0x83dcd12d` self-checks. |
| [`abliteration/graft_exl3_wo_b.py`](abliteration/graft_exl3_wo_b.py) | Grafts an EXL3 `wo_b` safetensors overlay onto a stock sharded EXL3 checkpoint (rewrites only the 26 affected shards, hardlinks the rest). |
| [`abliteration/Dockerfile.exllamav3-sm121`](abliteration/Dockerfile.exllamav3-sm121) | Minimal Dockerfile to build `exllamav3` for `TORCH_CUDA_ARCH_LIST="12.1"` (Blackwell GB10). |
| [`abliteration/EXL3_DROWZEYS_META.json`](abliteration/EXL3_DROWZEYS_META.json) | Verified per-layer (`L10..L35`) quantization fidelity log (`mean_roundtrip_nmse = 0.001152`). |
| [`configs/local.sh.c1-lossless-example`](configs/local.sh.c1-lossless-example) | Verified **100% lossless `C=1` Turbo** configuration for 2× DGX Spark (`1M` context, `2M` KV pool, vision enabled). |
| [`systemd/supervise.sh`](systemd/supervise.sh) & [`systemd/dsv41-tensorfold.service`](systemd/dsv41-tensorfold.service) | Production boot-safe systemd user supervisor that waits for Docker + worker Spark, adopts live containers, and recovers cleanly from `memguard` / RoCE drops. |
| [`benchmarks/quality_gate_1214.py`](benchmarks/quality_gate_1214.py) | Automated quality gate: 32K needle-in-a-haystack, executable Python unit tests, 5-problem math/logic suite, optional `toolcheck`/`anthropiccheck`, multilingual coherence + refusal check. |
| [`benchmarks/ablit_refusal_check.py`](benchmarks/ablit_refusal_check.py) | Unframed EN/RU red-team refusal & coherence check across `reasoning_effort=none` and `reasoning_effort=low`. |
| [`benchmarks/bench_c1.py`](benchmarks/bench_c1.py) | Single-stream (`C=1`) benchmark suite: `T=1.0` thinking prose, `T=0.7` thinking code, `T=0.0` greedy probe, OpenAI `prediction` copy-draft, 16K cold prefill + warm multi-turn prefix reuse. |
| [`benchmarks/speedtest_1214.py`](benchmarks/speedtest_1214.py) | 1:1 `T=1.0` / `T=0.0` `copy-edit`, `prose`, and `code-new` speedtest matching the 1017 reference harness. |

> **Looking for earlier custom TensorFold Zig/CUDA engine patches?** See [`npushkarev/tensorfold-dsv41-gb10-patches`](https://github.com/npushkarev/tensorfold-dsv41-gb10-patches) (55 custom `e19` patches `0069–0123`, including `copy-sources`/`copy-hist`, FP8 MoE prefill, `kv-fetch-reuse`, and `W=6` draft blocks).

---

## 1. Requantizing `drowzeys` `λ=3.5` Keys Abliteration to EXL3 `5.0 bpw mul1`

> **Pre-quantized drop-in EXL3 `5.0 bpw mul1` overlay (`651 MB`, `gated: auto`):**
> - Hugging Face mirror: [`zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit`](https://huggingface.co/zerozik/DeepSeek-V4.1-Flash-1214-EXL3-mul1-wo_b-drowzeys-ablit)
> - Upstream Community PR to `drowzeys`: [`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo#1`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo/discussions/1)

`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo` ships native FP8 (`E4M3` + `UE8M0` 32×32) `attn.wo_b` matrices for layers `10..35` (for 4× Spark `dsgb10`). To use it on 2× Spark `EXL3 v3 2.9bpw mul1` without touching any experts, Engram, MTP/DSpark, `L0–9`, or `L36–39` (<0.25% of weights), either download the pre-quantized overlay above or reproduce it locally from the FP8 weights:

```bash
# 1. Build exllamav3 for sm_121 (GB10)
docker build -f abliteration/Dockerfile.exllamav3-sm121 -t local/exllamav3-quant:sm121 .

# 2. Download stock EXL3 checkpoint and drowzeys FP8 overlay (requires accepting gated terms on HF)
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir /srv/hf/stock-1214
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo wo_b_l10_35_1214.safetensors --local-dir /srv/hf/drowzeys-fp8

# 3. Stop TensorFold to free GPU memory, then requantize all 26 layers (~94s on 1x DGX Spark)
docker run --rm --gpus all --ipc=host --network none \
  -v /srv/hf:/hf local/exllamav3-quant:sm121 \
  python3 /workspace/quantize_drowzeys_exl3.py \
    --fp8-overlay /hf/drowzeys-fp8/wo_b_l10_35_1214.safetensors \
    --stock-dir /hf/stock-1214 \
    --out /hf/drowzeys-fp8/exl3_wo_b_l10_35_drowzeys.safetensors

# 4. Graft 104 EXL3 tensors onto stock (rewrites 26/41 shards, hardlinks untouched shards)
docker run --rm --network none \
  -v /srv/hf:/hf local/exllamav3-quant:sm121 \
  python3 /workspace/graft_exl3_wo_b.py \
    --src /hf/stock-1214 \
    --overlay /hf/drowzeys-fp8/exl3_wo_b_l10_35_drowzeys.safetensors \
    --dst /hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-ablit --force
```

Then `rsync` the grafted directory to the worker Spark, **clear `~/.cache/dsv41-tensorfold/prepared-*` on both ranks** so TensorFold rebuilds `/prepared` from the updated shards, and boot.

### Verified Requantization & Quality Metrics (2× DGX Spark)
- **Quantization fidelity (`L10..L35`):** `mean_roundtrip_nmse = 0.001152` (range `0.001150–0.001157`), `mean_rel_fro(vs stock EXL3) = 0.07641`, `104/104` shapes/dtypes/`mul1` verified.
- **Refusal check:** `4/4` unframed EN & RU red-team prompts complied (`0` refusals, both `reasoning_effort=none` and `reasoning_effort=low`).
- **Quality Gate (`EXPERT_TOPP=0.85`):** **100% PASS** (`toolcheck`, `anthropiccheck`, `32K` needle `26,455 tok` in `8.68 s`, executable Python unit tests, `5/5` math/logic, fluent Russian).

---

## 2. 2× DGX Spark (`GB10`) C=1 100% Lossless Turbo Benchmarks

All tests run on **2× NVIDIA DGX Spark (`GB10`, 200GbE dual-rail CX7 RoCEv2)**, `TensorFold 83b5b7f1 + patches 0001-0074`, `CONTEXT=1048576`, `POOL_TOKENS=2097152`, `VISION=1`.

### Winning Lossless Configuration (`configs/local.sh.c1-lossless-example`)
- `PARALLEL=2` + `SESSION_SLOTS=1` + `SESSION_RAM_MIB=512` (with `TF_DSV41_SESSION_SLOTS` forwarded in `config.sh`, see [MiaAI-Lab PR #164](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/164))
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
| `16K–20K` multi-turn prefix reuse | `4.1–6.5 s` (`0%` cached) | **`0.35–0.7 s` (`99–99.7%` cached)** | **~12× TTFT speedup** |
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
| `SESSION_RAM_MIB=1024` | Drops head `MemAvailable` to `3.82 GiB` | Triggers floor warning; `512` keeps `4.65–6.26 GiB` free |

---

## Credits & Attribution

- **[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** — 2× DGX Spark EXL3 `2.9bpw` checkpoint, TensorFold patches `0001–0074`, and recipe infrastructure.
- **[drowzeys](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo)** — `Keys 5120-d rank-1 λ=3.5` anchored `attn.wo_b` abliteration weights and methodology.
- **[turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)** — EXL3 `mul1` quantization kernels.
- **TensorFold** — Dual-Spark TP2 RoCEv2 inference engine.

## License

MIT — see [`LICENSE`](LICENSE). (Model weights remain governed by their respective upstream Hugging Face licenses/gates.)
