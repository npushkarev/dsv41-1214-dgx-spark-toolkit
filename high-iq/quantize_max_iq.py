#!/usr/bin/env python3
"""Pure Max-IQ Selective-Bpw EXL3 mul1 Quantizer for DeepSeek-V4.1-Flash-1214 (2x DGX Spark).

Upgrades on top of DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-ablit-high-iq:
  1. `wob_ablit_k6`:       L10..35 attn.wo_b (drowzeys lambda=3.5 abliteration, MXFP8 E4M3/UE8M0 32x32)
                           K=5 (k2=10) -> K=6 (k2=12) [+65.0 MiB/rank TP=2]
  2. `experts_l18_25_k3`:  L18..25 routed experts (official MXFP4 E2M1/UE8M0 1x32)
                           K=2.5 (k2=5) -> K=3.0 (k2=6) [+405.0 MiB/rank/layer]
  3. `experts_l24_31_k35`: L24..31 Looped core routed experts (official MXFP4 E2M1/UE8M0 1x32)
                           K=2.5/3.0 (k2=5/6) -> K=3.5 (k2=7) [+810 MiB/rank on L24..25, +405 MiB/rank on L26..31]
  4. `experts_l32_35_k35`: (Optional) L32..35 remaining Looped core routed experts
                           K=3.0 (k2=6) -> K=3.5 (k2=7) [+405.0 MiB/rank/layer]

Note on `head` (lm_head):
  TensorFold dsv41 EXL3 loader does NOT natively accept raw BF16 `head.weight` (plan.zig:396 /
  names.zig:76 / block.zig:628 require EXL3 `head.{trellis,suh,svh,mul1}`). `*-ablit-high-iq`
  already has `head` at EXL3 K=8 (8.0 bpw mul1, NMSE=6.31e-5, 9.56x cleaner than stock K=6).

SAFETY INVARIANTS:
  - `L10..35 attn.wo_b` is ONLY ever quantized from `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`
    (`wo_b_l10_35_1214.safetensors`), NEVER from stock `deepseek-ai` weights!
  - Mandatory before-quant self-check reconstructs the existing EXL3 tensor from `--base-dir` and
    verifies `existing_nmse` is below the expected noise floor (catches any transpose, nibble-order,
    UE8M0 scale, or abliteration-source mismatch immediately).
  - Mandatory after-quant self-check verifies `new_nmse < existing_nmse`, exact `.trellis` shape
    `[in/16, out/16, k2*8]`, `.suh`/`.svh` shapes/dtypes, and `.mul1 == 0x83dcd12d`.
  - Per-layer resumable overlays (`wo_b_l10_35_drowzeys_k6.safetensors`, `experts_L{L:02d}_k{bpw}.safetensors`).
  - Supports `--layers` subset for 2-node parallel quantization across spark-2 + spark-1.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import struct
import time

ABLIT_MIN_LAYER = 10
ABLIT_MAX_LAYER = 35
EXPECTED_MUL1 = 0x83DCD12D
DROWZEYS_SOURCE_ID = "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"

# OCP MXFP4 E2M1 16-entry LUT (index = 4-bit code [sign:1, exp:2, mant:1])
E2M1_LUT_LIST = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

VALID_GROUPS = ("wob_ablit_k6", "experts_l18_25_k3", "experts_l24_31_k35", "experts_l32_35_k35")


def read_st_header(path: str) -> tuple[dict, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", {}) or {}
    return hdr, meta


def parse_layer_filter(raw: str | None) -> set[int] | None:
    if not raw:
        return None
    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def build_target_plan(
    wanted_groups: list[str], layer_filter: set[int] | None
) -> tuple[list[int], dict[int, float]]:
    """Resolve non-overlapping target plan.
    If both experts_l18_25_k3 and experts_l24_31_k35 are requested, L24..25 target 3.5 directly
    (max bitrate wins) so no layer is quantized twice.
    """
    wob_layers: list[int] = []
    expert_layers: dict[int, float] = {}

    if "wob_ablit_k6" in wanted_groups:
        wob_layers = [
            L for L in range(ABLIT_MIN_LAYER, ABLIT_MAX_LAYER + 1)
            if layer_filter is None or L in layer_filter
        ]

    def set_exp(lo: int, hi: int, k_bpw: float) -> None:
        for L in range(lo, hi + 1):
            if layer_filter is not None and L not in layer_filter:
                continue
            expert_layers[L] = max(expert_layers.get(L, 0.0), k_bpw)

    if "experts_l18_25_k3" in wanted_groups:
        set_exp(18, 25, 3.0)
    if "experts_l24_31_k35" in wanted_groups:
        set_exp(24, 31, 3.5)
    if "experts_l32_35_k35" in wanted_groups:
        set_exp(32, 35, 3.5)

    return wob_layers, dict(sorted(expert_layers.items()))


def run_dry_run(
    base_dir: str,
    drowzeys_file: str | None,
    official_index: str | None,
    official_dir: str | None,
    wob_layers: list[int],
    expert_layers: dict[int, float],
) -> None:
    """Low-RAM (<50 MiB), zero-GPU verification of all target headers, shard maps, and RAM deltas."""
    idx_path = os.path.join(base_dir, "model.safetensors.index.json")
    wmap = json.load(open(idx_path))["weight_map"]

    touched_base_shards: set[str] = set()
    for L in wob_layers:
        touched_base_shards.add(wmap[f"layers.{L}.attn.wo_b.trellis"])
    for L in expert_layers:
        for e in range(384):
            for p in ("w1", "w2", "w3"):
                touched_base_shards.add(wmap[f"layers.{L}.ffn.experts.{e}.{p}.trellis"])

    base_hdrs: dict[str, dict] = {}
    for sn in sorted(touched_base_shards):
        base_hdrs[sn], _ = read_st_header(os.path.join(base_dir, sn))

    print(f"=== DRY-RUN PLAN (base: {base_dir}) ===")
    total_delta_bytes = 0
    total_matrices = 0

    if wob_layers:
        assert drowzeys_file and os.path.isfile(drowzeys_file), (
            f"--drowzeys-fp8 required for wob_ablit_k6 (got: {drowzeys_file})"
        )
        dr_hdr, _ = read_st_header(drowzeys_file)
        assert len(dr_hdr) == 52, f"Expected 52 tensors in drowzeys wo_b overlay, got {len(dr_hdr)}"
        wob_delta = 0
        for L in wob_layers:
            b = f"layers.{L}.attn.wo_b"
            assert f"{b}.weight" in dr_hdr and f"{b}.scale" in dr_hdr, f"Missing {b} in {drowzeys_file}"
            assert dr_hdr[f"{b}.weight"]["dtype"] == "F8_E4M3" and dr_hdr[f"{b}.weight"]["shape"] == [5120, 8192]
            assert dr_hdr[f"{b}.scale"]["dtype"] == "F8_E8M0" and dr_hdr[f"{b}.scale"]["shape"] == [160, 256]
            sn = wmap[f"{b}.trellis"]
            sh = base_hdrs[sn][f"{b}.trellis"]["shape"]
            k2_old = sh[2] // 8
            k2_new = 12
            assert sh[:2] == [512, 320] and sh[2] % 8 == 0, f"Unexpected base trellis {b}: {sh}"
            assert k2_new > k2_old, f"{b}: base already k2={k2_old} >= {k2_new}"
            wob_delta += sh[0] * sh[1] * (k2_new - k2_old) * 8 * 2
        total_delta_bytes += wob_delta
        total_matrices += len(wob_layers)
        print(
            f"  [wob_ablit_k6] {len(wob_layers)} matrices (L{wob_layers[0]}..L{wob_layers[-1]} attn.wo_b, "
            f"drowzeys lambda=3.5 verified): k2 10->12 (5.0->6.0 bpw) | "
            f"+{wob_delta / (1024**2):.2f} MiB total (+{wob_delta / (2 * 1024**2):.2f} MiB/rank TP=2)"
        )

    off_wmap = None
    if official_index and os.path.isfile(official_index):
        off_wmap = json.load(open(official_index))["weight_map"]
    elif official_dir and os.path.isfile(os.path.join(official_dir, "model.safetensors.index.json")):
        off_wmap = json.load(open(os.path.join(official_dir, "model.safetensors.index.json")))["weight_map"]

    needed_official_shards: set[str] = set()
    if expert_layers:
        exp_delta = 0
        for L, k_new in expert_layers.items():
            k2_new = int(round(k_new * 2))
            assert k2_new in (6, 7), f"Unsupported routed expert k2={k2_new}"
            l_delta = 0
            k2_olds: set[int] = set()
            for e in range(384):
                for p in ("w1", "w2", "w3"):
                    b = f"layers.{L}.ffn.experts.{e}.{p}"
                    sn = wmap[f"{b}.trellis"]
                    sh = base_hdrs[sn][f"{b}.trellis"]["shape"]
                    assert sh[2] % 8 == 0, f"Bad trellis width {b}: {sh}"
                    k2_old = sh[2] // 8
                    k2_olds.add(k2_old)
                    assert k2_new > k2_old, f"{b}: base k2={k2_old} >= target k2={k2_new}"
                    l_delta += sh[0] * sh[1] * (k2_new - k2_old) * 8 * 2
                    if off_wmap is not None:
                        needed_official_shards.add(off_wmap[f"{b}.weight"])
                        needed_official_shards.add(off_wmap[f"{b}.scale"])
            exp_delta += l_delta
            total_matrices += 1152
            k_old_s = "/".join(f"{x/2:g}" for x in sorted(k2_olds))
            src_sh = sorted({off_wmap[f"layers.{L}.ffn.experts.0.w1.weight"]} if off_wmap else {"<index not provided>"})
            present = ""
            if official_dir and off_wmap:
                fp = os.path.join(official_dir, src_sh[0])
                present = " [ON DISK]" if os.path.isfile(fp) else " [NEED DOWNLOAD]"
            print(
                f"  [experts L{L:02d}] 1,152 matrices: {k_old_s} -> {k_new:g} bpw (k2->{k2_new}) | "
                f"+{l_delta/(1024**2):.1f} MiB total (+{l_delta/(2*1024**2):.1f} MiB/rank) | "
                f"src={src_sh[0]}{present}"
            )
        total_delta_bytes += exp_delta

    print(
        f"=== DRY-RUN OK: {total_matrices:,} matrices across {len(touched_base_shards)} base shards | "
        f"total delta +{total_delta_bytes / (1024**3):.3f} GiB "
        f"(+{total_delta_bytes / (2 * 1024**3):.3f} GiB/rank TP=2) ==="
    )
    if needed_official_shards:
        sh_list = ", ".join(sorted(needed_official_shards))
        print(f"Required official MXFP4 shards ({len(needed_official_shards)}): {sh_list}")


def dequant_fp8_ue8m0_32x32(weight_fp8, scale_ue8m0):
    import torch
    w = weight_fp8.to(torch.float32)
    raw = scale_ue8m0.view(torch.uint8).to(torch.int32)
    s = torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw - 127)
    assert w.shape[0] == s.shape[0] * 32 and w.shape[1] == s.shape[1] * 32, (w.shape, s.shape)
    return (w * s.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)).contiguous()


def dequant_mxfp4_ue8m0_1x32(weight_i8, scale_ue8m0, lut_f32):
    """Exact OCP MXFP4 E2M1 (low nibble = even k, high nibble = odd k) + UE8M0 1x32 -> float32 [out, in]."""
    import torch
    u = weight_i8.view(torch.uint8)
    out_f, half_in = u.shape
    in_f = half_in * 2
    lo = (u & 0x0F).to(torch.long)
    hi = ((u >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut_f32[lo], lut_f32[hi]), dim=-1).reshape(out_f, in_f)
    raw = scale_ue8m0.view(torch.uint8).to(torch.int32)
    assert raw.shape == (out_f, in_f // 32), (raw.shape, (out_f, in_f // 32))
    s = torch.ldexp(torch.ones_like(raw, dtype=torch.float32), raw - 127)
    return (vals * s.repeat_interleave(32, dim=1)).contiguous()


def reconstruct_exl3_io(trellis, suh, svh, k_bpw: float):
    import torch
    import exllamav3_ext as ext
    in_f = suh.shape[0]
    out_f = svh.shape[0]
    w_half = torch.empty((in_f, out_f), dtype=torch.float16, device=trellis.device)
    ext.reconstruct_had_slice(w_half, trellis, suh, svh, float(k_bpw), False, True, 0)
    return w_half.float()


def make_fallback_H(in_f: int, base: str, dev):
    import torch
    return {
        "H": torch.zeros(in_f, in_f, device="meta"),
        "first_key": base,
        "count": 0,
        "finalized": False,
        "num_total": 0,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }


def make_identity_H(in_f: int, base: str, dev):
    import torch
    return {
        "H": torch.eye(in_f, dtype=torch.float32, device=dev),
        "first_key": base,
        "count": 1,
        "finalized": False,
        "num_total": 1,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }


def quantize_wob_ablit_k6(
    wob_layers: list[int],
    base_dir: str,
    wmap: dict[str, str],
    drowzeys_file: str,
    out_dir: str,
    dev,
    device_idx: int,
) -> tuple[str, list[dict]]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    out_st = os.path.join(out_dir, "wo_b_l10_35_drowzeys_k6.safetensors")
    out_meta = os.path.join(out_dir, "wo_b_l10_35_drowzeys_k6.json")
    if os.path.isfile(out_st) and os.path.isfile(out_meta):
        prev = json.load(open(out_meta))
        if len(prev) == len(wob_layers):
            print(f"[wob_ablit_k6] Resuming verified overlay ({len(wob_layers)} matrices): {out_st}", flush=True)
            return out_st, prev

    out_tensors: dict[str, torch.Tensor] = {}
    stats: list[dict] = []
    t_grp = time.time()

    with safe_open(drowzeys_file, framework="pt", device="cpu") as f_dr:
        for idx_i, L in enumerate(wob_layers, 1):
            t0 = time.time()
            base = f"layers.{L}.attn.wo_b"
            shard_path = os.path.join(base_dir, wmap[f"{base}.trellis"])
            with safe_open(shard_path, framework="pt", device="cpu") as f_st:
                st_trellis = f_st.get_tensor(f"{base}.trellis")
                st_suh = f_st.get_tensor(f"{base}.suh")
                st_svh = f_st.get_tensor(f"{base}.svh")
                st_mul1 = f_st.get_tensor(f"{base}.mul1")

            k2_old = st_trellis.shape[-1] // 8
            k_old = k2_old / 2.0
            assert st_trellis.shape[-1] == k2_old * 8
            assert (st_mul1.item() & 0xFFFFFFFF) == EXPECTED_MUL1
            assert k2_old == 10, f"{base}: expected existing K=5 (k2=10), got k2={k2_old}"

            w_fp8 = f_dr.get_tensor(f"{base}.weight").to(dev)
            s_ue8 = f_dr.get_tensor(f"{base}.scale").to(dev)
            w_io = dequant_fp8_ue8m0_32x32(w_fp8, s_ue8).t().contiguous()
            del w_fp8, s_ue8
            in_f, out_f = w_io.shape
            assert in_f == st_suh.shape[0] and out_f == st_svh.shape[0]

            # 1. Self-check against existing abliterated K=5 EXL3 (proves BOTH are drowzeys lambda=3.5!)
            w_old = reconstruct_exl3_io(st_trellis.to(dev), st_suh.to(dev), st_svh.to(dev), k_old)
            old_nmse = ((w_old - w_io).pow(2).sum() / w_io.pow(2).sum()).item()
            del w_old, st_trellis, st_suh, st_svh
            if old_nmse > 0.0025:
                raise RuntimeError(
                    f"ABLIT SELF-CHECK FAILED on {base}: old_nmse={old_nmse:.6f} > 0.0025 "
                    f"(expected ~0.00115 vs drowzeys K=5; check base_dir & drowzeys_file!)"
                )

            # 2. Quantize to K=6 mul1
            qa = {
                "K": 6,
                "seed": 1000 + L,
                "devices": [device_idx],
                "device_ratios": None,
                "apply_out_scales": True,
                "mul1": True,
                "debug_dir": "/tmp/exl3_debug",
            }
            w_q, proxy_err, q_tensors = quantize_exl3(w_io.clone(), make_fallback_H(in_f, base, dev), qa, True)
            del w_q
            q_trellis = q_tensors["trellis"].cpu().contiguous()
            q_suh = q_tensors["suh"].cpu().contiguous()
            q_svh = q_tensors["svh"].cpu().contiguous()
            q_mul1 = q_tensors["mul1"].cpu().contiguous()
            assert list(q_trellis.shape) == [in_f // 16, out_f // 16, 96] and q_trellis.dtype == torch.int16
            assert list(q_suh.shape) == [in_f] and q_suh.dtype == torch.float16
            assert list(q_svh.shape) == [out_f] and q_svh.dtype == torch.float16
            assert q_mul1.dtype == st_mul1.dtype and q_mul1.item() == st_mul1.item()

            # 3. Post-check strict NMSE improvement
            w_new = reconstruct_exl3_io(q_trellis.to(dev), q_suh.to(dev), q_svh.to(dev), 6.0)
            new_nmse = ((w_new - w_io).pow(2).sum() / w_io.pow(2).sum()).item()
            del w_new, w_io, q_tensors
            torch.cuda.empty_cache()

            if not (new_nmse < old_nmse):
                raise RuntimeError(f"QUALITY FAILED on {base}: new_nmse={new_nmse:.6f} >= old_nmse={old_nmse:.6f}")

            out_tensors[f"{base}.trellis"] = q_trellis
            out_tensors[f"{base}.suh"] = q_suh
            out_tensors[f"{base}.svh"] = q_svh
            out_tensors[f"{base}.mul1"] = q_mul1
            dt = time.time() - t0
            stats.append({
                "name": base,
                "k_old": k_old,
                "k_new": 6.0,
                "old_nmse": round(old_nmse, 7),
                "new_nmse": round(new_nmse, 7),
                "nmse_reduction_x": round(old_nmse / max(new_nmse, 1e-12), 2),
                "proxy_err": round(float(proxy_err), 7),
                "seconds": round(dt, 2),
            })
            print(
                f"[wob_ablit_k6 {idx_i:2d}/{len(wob_layers)}] {base}: K 5->6 "
                f"nmse {old_nmse:.6f} -> {new_nmse:.6f} ({old_nmse/new_nmse:.2f}x better, {dt:.2f}s)",
                flush=True,
            )

    os.makedirs(out_dir, exist_ok=True)
    save_file(
        out_tensors,
        out_st,
        metadata={
            "group": "wob_ablit_k6",
            "ablit_source": DROWZEYS_SOURCE_ID,
            "ablit_lambda": "3.5",
            "codebook": "mul1",
            "apply_out_scales": "true",
            "k_new": "6",
        },
    )
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[wob_ablit_k6] DONE {len(stats)} matrices in {time.time() - t_grp:.1f}s -> {out_st}", flush=True)
    return out_st, stats


def quantize_expert_layer(
    L: int,
    k_new: float,
    base_dir: str,
    wmap: dict[str, str],
    official_dir: str,
    off_wmap: dict[str, str],
    out_dir: str,
    dev,
    device_idx: int,
    expert_batch: int,
) -> tuple[str, list[dict]]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, quantize_exl3_batch

    k2_new = int(round(k_new * 2))
    k_arg = int(k_new) if float(k_new).is_integer() else float(k_new)
    tag = f"experts_L{L:02d}_k{k_new:g}"
    out_st = os.path.join(out_dir, f"{tag}.safetensors")
    out_meta = os.path.join(out_dir, f"{tag}.json")
    if os.path.isfile(out_st) and os.path.isfile(out_meta):
        prev = json.load(open(out_meta))
        if len(prev) == 1152:
            print(f"[{tag}] Resuming verified overlay (1,152 matrices): {out_st}", flush=True)
            return out_st, prev

    lut_f32 = torch.tensor(E2M1_LUT_LIST, dtype=torch.float32, device=dev)
    out_tensors: dict[str, torch.Tensor] = {}
    stats: list[dict] = []
    t_layer = time.time()

    base_shards: dict[str, object] = {}
    off_shards: dict[str, object] = {}

    def get_base(k: str):
        sn = wmap[k]
        if sn not in base_shards:
            base_shards[sn] = safe_open(os.path.join(base_dir, sn), framework="pt", device="cpu")
        return base_shards[sn].get_tensor(k)

    def get_off(k: str):
        sn = off_wmap[k]
        if sn not in off_shards:
            fp = os.path.join(official_dir, sn)
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"Missing official MXFP4 shard {fp} (needed for {k})")
            off_shards[sn] = safe_open(fp, framework="pt", device="cpu")
        return off_shards[sn].get_tensor(k)

    done_cnt = 0
    for proj in ("w1", "w3", "w2"):
        for e0 in range(0, 384, expert_batch):
            e1 = min(384, e0 + expert_batch)
            t_b = time.time()
            batch_bases = []
            batch_w_io = []
            batch_old_nmse = []
            batch_k_old = []
            batch_mul1 = []
            batch_qa = []

            for e in range(e0, e1):
                base = f"layers.{L}.ffn.experts.{e}.{proj}"
                st_trellis = get_base(f"{base}.trellis")
                st_suh = get_base(f"{base}.suh")
                st_svh = get_base(f"{base}.svh")
                st_mul1 = get_base(f"{base}.mul1")

                k2_old = st_trellis.shape[-1] // 8
                k_old = k2_old / 2.0
                assert st_trellis.shape[-1] == k2_old * 8
                assert (st_mul1.item() & 0xFFFFFFFF) == EXPECTED_MUL1
                assert k2_new > k2_old, f"{base}: target k2={k2_new} <= existing k2={k2_old}"

                w_i8 = get_off(f"{base}.weight").to(dev)
                s_ue8 = get_off(f"{base}.scale").to(dev)
                w_io = dequant_mxfp4_ue8m0_1x32(w_i8, s_ue8, lut_f32).t().contiguous()
                del w_i8, s_ue8
                in_f, out_f = w_io.shape
                assert in_f == st_suh.shape[0] and out_f == st_svh.shape[0]

                # 1. Self-check existing EXL3 vs dequantized MXFP4 reference
                w_old = reconstruct_exl3_io(st_trellis.to(dev), st_suh.to(dev), st_svh.to(dev), k_old)
                old_nmse = ((w_old - w_io).pow(2).sum() / w_io.pow(2).sum()).item()
                del w_old, st_trellis, st_suh, st_svh

                if old_nmse > 0.12:
                    raise RuntimeError(
                        f"MXFP4 SELF-CHECK FAILED on {base}: old_nmse={old_nmse:.6f} > 0.12 "
                        f"(check MXFP4 nibble order / transpose / scale!)"
                    )

                batch_bases.append(base)
                batch_w_io.append(w_io if expert_batch == 1 else w_io.cpu())
                batch_old_nmse.append(old_nmse)
                batch_k_old.append(k_old)
                batch_mul1.append(st_mul1)
                batch_qa.append({
                    "K": k_arg,
                    "seed": L * 2000 + e * 4 + {"w1": 1, "w2": 2, "w3": 3}[proj],
                    "devices": [device_idx],
                    "device_ratios": None,
                    "apply_out_scales": True,
                    "mul1": True,
                    "debug_dir": "/tmp/exl3_debug",
                })

            if expert_batch == 1:
                w_io = batch_w_io[0]
                in_f, out_f = w_io.shape
                w_q, proxy_err, q_tensors = quantize_exl3(
                    w_io.clone(), make_fallback_H(in_f, batch_bases[0], dev), batch_qa[0], True
                )
                del w_q
                results = [(proxy_err, q_tensors)]
            else:
                in_f = batch_w_io[0].shape[0]
                shared_H = make_identity_H(in_f, batch_bases[0], dev)
                ref_cpus = [w.clone() for w in batch_w_io]
                results = quantize_exl3_batch(
                    batch_w_io, [shared_H] * len(batch_bases), batch_qa, None, False
                )
                del shared_H
                batch_w_io = ref_cpus

            dt_each = (time.time() - t_b) / len(batch_bases)
            for base, w_ref, old_nmse, k_old, st_mul1, (proxy_err, q_tensors) in zip(
                batch_bases, batch_w_io, batch_old_nmse, batch_k_old, batch_mul1, results
            ):
                in_f, out_f = w_ref.shape
                q_trellis = q_tensors["trellis"].cpu().contiguous()
                q_suh = q_tensors["suh"].cpu().contiguous()
                q_svh = q_tensors["svh"].cpu().contiguous()
                q_mul1 = q_tensors["mul1"].cpu().contiguous()
                exp_sh = [in_f // 16, out_f // 16, k2_new * 8]
                assert list(q_trellis.shape) == exp_sh and q_trellis.dtype == torch.int16, (
                    f"{base}.trellis: got {list(q_trellis.shape)}/{q_trellis.dtype} vs {exp_sh}/int16"
                )
                assert list(q_suh.shape) == [in_f] and q_suh.dtype == torch.float16
                assert list(q_svh.shape) == [out_f] and q_svh.dtype == torch.float16
                assert q_mul1.dtype == st_mul1.dtype and q_mul1.item() == st_mul1.item()

                w_ref_dev = w_ref.to(dev) if w_ref.device != dev else w_ref
                w_new = reconstruct_exl3_io(q_trellis.to(dev), q_suh.to(dev), q_svh.to(dev), k_new)
                new_nmse = ((w_new - w_ref_dev).pow(2).sum() / w_ref_dev.pow(2).sum()).item()
                del w_new, w_ref_dev

                if not (new_nmse < old_nmse):
                    raise RuntimeError(
                        f"QUALITY SELF-CHECK FAILED on {base}: new_nmse={new_nmse:.6f} >= old_nmse={old_nmse:.6f}"
                    )

                out_tensors[f"{base}.trellis"] = q_trellis
                out_tensors[f"{base}.suh"] = q_suh
                out_tensors[f"{base}.svh"] = q_svh
                out_tensors[f"{base}.mul1"] = q_mul1
                stats.append({
                    "name": base,
                    "k_old": k_old,
                    "k_new": float(k_new),
                    "old_nmse": round(old_nmse, 7),
                    "new_nmse": round(new_nmse, 7),
                    "nmse_reduction_x": round(old_nmse / max(new_nmse, 1e-12), 2),
                    "proxy_err": round(float(proxy_err), 7),
                    "seconds": round(dt_each, 3),
                })
                done_cnt += 1

            del batch_w_io, results
            torch.cuda.empty_cache()
            if done_cnt <= 32 or done_cnt == 1152 or done_cnt % 128 == 0:
                last = stats[-1]
                print(
                    f"[{tag} {done_cnt:4d}/1152] {last['name']}: {last['k_old']:g}->{last['k_new']:g} bpw "
                    f"nmse {last['old_nmse']:.6f} -> {last['new_nmse']:.6f} ({last['nmse_reduction_x']:.2f}x, "
                    f"{dt_each:.2f}s/mat, elapsed {time.time() - t_layer:.0f}s)",
                    flush=True,
                )

    base_shards.clear()
    off_shards.clear()
    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(out_dir, exist_ok=True)
    save_file(
        out_tensors,
        out_st,
        metadata={
            "group": tag,
            "layer": str(L),
            "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "source_format": "mxfp4_e2m1_ue8m0_1x32",
            "codebook": "mul1",
            "apply_out_scales": "true",
            "k_new": str(k_new),
            "k2_new": str(k2_new),
        },
    )
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    mo = sum(s["old_nmse"] for s in stats) / len(stats)
    mn = sum(s["new_nmse"] for s in stats) / len(stats)
    print(
        f"[{tag}] DONE 1,152 matrices in {time.time() - t_layer:.1f}s | "
        f"mean NMSE {mo:.6f} -> {mn:.6f} ({mo/mn:.2f}x) -> {out_st}",
        flush=True,
    )
    del out_tensors
    gc.collect()
    return out_st, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-dir",
        default="/srv/dsv41-hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-ablit-high-iq",
        help="Existing EXL3 ablit-high-iq checkpoint directory",
    )
    ap.add_argument(
        "--drowzeys-fp8",
        default="/tmp/maxiq_prep/src_drowzeys/wo_b_l10_35_1214.safetensors",
        help="Path to drowzeys wo_b_l10_35_1214.safetensors (MXFP8)",
    )
    ap.add_argument(
        "--official-dir",
        default="/tmp/maxiq_prep/src_official_mxfp4",
        help="Directory holding downloaded official MXFP4 expert shards (model-00021..00034-of-00048.safetensors)",
    )
    ap.add_argument(
        "--official-index",
        default="/tmp/maxiq_prep/src_deepseek_meta/model.safetensors.index.json",
        help="Official deepseek-ai model.safetensors.index.json",
    )
    ap.add_argument(
        "--out-dir",
        default="/tmp/maxiq_prep/overlays",
        help="Output directory for per-group / per-layer EXL3 overlays",
    )
    ap.add_argument(
        "--groups",
        default="wob_ablit_k6,experts_l18_25_k3,experts_l24_31_k35",
        help=f"Comma-separated groups from {','.join(VALID_GROUPS)}",
    )
    ap.add_argument(
        "--layers",
        default=None,
        help="Optional layer subset (e.g. 18-24 for spark-2, 25-31 for spark-1)",
    )
    ap.add_argument(
        "--expert-batch",
        type=int,
        default=16,
        help="Batch size for quantize_exl3_batch on routed experts (1 = serial quantize_exl3; default 16)",
    )
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    ap.add_argument("--dry-run", action="store_true", help="Validate headers, shard map, and RAM deltas without GPU")
    args = ap.parse_args()

    wanted_groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    for g in wanted_groups:
        if g not in VALID_GROUPS:
            raise SystemExit(f"Unknown group: {g} (valid: {VALID_GROUPS})")

    layer_filter = parse_layer_filter(args.layers)
    wob_layers, expert_layers = build_target_plan(wanted_groups, layer_filter)

    if args.dry_run:
        run_dry_run(
            args.base_dir, args.drowzeys_fp8, args.official_index, args.official_dir, wob_layers, expert_layers
        )
        return

    import torch
    dev = torch.device("cuda", args.device)
    wmap = json.load(open(os.path.join(args.base_dir, "model.safetensors.index.json")))["weight_map"]
    off_wmap = json.load(open(args.official_index))["weight_map"] if expert_layers else {}

    t_all = time.time()
    summary = {"base_dir": args.base_dir, "groups": wanted_groups, "overlays": []}

    if wob_layers:
        st_p, st_stats = quantize_wob_ablit_k6(
            wob_layers, args.base_dir, wmap, args.drowzeys_fp8, args.out_dir, dev, args.device
        )
        summary["overlays"].append({"file": os.path.basename(st_p), "matrices": len(st_stats)})

    for L, k_new in expert_layers.items():
        st_p, st_stats = quantize_expert_layer(
            L, k_new, args.base_dir, wmap, args.official_dir, off_wmap, args.out_dir, dev, args.device, args.expert_batch
        )
        summary["overlays"].append({"file": os.path.basename(st_p), "layer": L, "k_new": k_new, "matrices": len(st_stats)})

    summary["total_seconds"] = round(time.time() - t_all, 1)
    with open(os.path.join(args.out_dir, "MAX_IQ_QUANT_SUMMARY.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"ALL DONE in {summary['total_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
