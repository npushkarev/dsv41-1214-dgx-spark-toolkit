#!/usr/bin/env python3
"""Quantize high-leverage always-active dense weights of DeepSeek-V4.1-Flash-1214
(BF16 head.weight + OCP MXFP8 E4M3/UE8M0 32x32 shared_experts, attn, and MTP drafter)
to higher-precision EXL3 mul1 (head -> 8.0 bpw K=8; mtp/shared/attn -> 6.0 bpw K=6)
for 2x DGX Spark unified-RAM headroom (~+458 MiB/rank).

CRITICAL SAFETY INVARIANT:
  - layers.10..35.attn.wo_b (drowzeys lambda=3.5 abliteration) are STRICTLY EXCLUDED
    and never touched, preserving uncensored/abliterated weights 100% bit-for-bit.

Built-in mathematical self-checks on EVERY matrix:
  1. Reconstructs the existing EXL3 matrix from --stock-dir at its original K_old and verifies
     stock_nmse(W_stock, W_ref) matches the expected quantization noise floor (aborts immediately
     on any transpose, slice-order, or UE8M0 scale error).
  2. Verifies upgraded K_new EXL3 roundtrip_nmse < stock_nmse on every single matrix.
  3. Verifies exact suh/svh shapes, trellis shape [in/16, out/16, K_new*16], dtypes, and
     mul1 == 0x83dcd12d parity against --stock-dir.
"""
import argparse
import gc
import glob
import json
import os
import struct
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3


ABLIT_MIN_LAYER = 10
ABLIT_MAX_LAYER = 35
EXPECTED_MUL1 = 0x83DCD12D


def is_protected_ablit_wob(base: str) -> bool:
    if base.startswith("layers.") and base.endswith(".attn.wo_b"):
        lid = int(base.split(".")[1])
        return ABLIT_MIN_LAYER <= lid <= ABLIT_MAX_LAYER
    return False


def dequant_fp8_ue8m0_32x32(weight_fp8: torch.Tensor, scale_ue8m0: torch.Tensor) -> torch.Tensor:
    """Exact OCP MXFP8 E4M3 + UE8M0 32x32 block dequantization -> float32 [out, in]."""
    w = weight_fp8.to(torch.float32)
    raw = scale_ue8m0.view(torch.uint8).to(torch.int32)
    exp = raw - 127
    s = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    assert w.shape[0] == s.shape[0] * 32 and w.shape[1] == s.shape[1] * 32, (w.shape, s.shape)
    s_full = s.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return (w * s_full).contiguous()


def reconstruct_exl3_half(
    trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, K: int
) -> torch.Tensor:
    """Reconstruct EXL3 mul1 matrix into original basis [in_features, out_features] float16."""
    in_f = suh.shape[0]
    out_f = svh.shape[0]
    w_half = torch.empty((in_f, out_f), dtype=torch.float16, device=trellis.device)
    ext.reconstruct_had_slice(w_half, trellis, suh, svh, K, False, True, 0)
    return w_half


def strip_nmse_bf16_vs_half(w_ref_bf16_cpu: torch.Tensor, w_rec_half_dev: torch.Tensor, strip: int = 512) -> float:
    """Low-memory strip-wise NMSE ||rec - ref||^2 / ||ref||^2 without materializing two FP32 matrices."""
    in_f = w_ref_bf16_cpu.shape[0]
    dev = w_rec_half_dev.device
    err_sq = 0.0
    ref_sq = 0.0
    for i in range(0, in_f, strip):
        j = min(in_f, i + strip)
        r = w_ref_bf16_cpu[i:j].to(device=dev, dtype=torch.float32)
        q = w_rec_half_dev[i:j].to(dtype=torch.float32)
        diff = q - r
        err_sq += diff.pow(2).sum().item()
        ref_sq += r.pow(2).sum().item()
        del r, q, diff
    return err_sq / ref_sq


def index_source_dense(source_dense_dir: str, head_shard: str) -> dict[str, str]:
    key_to_file: dict[str, str] = {}
    if head_shard and os.path.isfile(head_shard):
        with open(head_shard, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl))
        for k in hdr:
            if k != "__metadata__":
                key_to_file[k] = head_shard
    for p in sorted(glob.glob(os.path.join(source_dense_dir, "*.safetensors"))):
        with open(p, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl))
        for k in hdr:
            if k != "__metadata__":
                key_to_file[k] = p
    return key_to_file


def classify_group(base: str) -> tuple[str, int] | None:
    if is_protected_ablit_wob(base):
        return None
    if base == "head":
        return ("head", 8)
    if base.startswith("mtp."):
        return ("mtp", 6)
    if ".ffn.shared_experts." in base:
        return ("shared", 6)
    if base.startswith("layers.") and ".attn." in base:
        if ".indexer." in base:
            return None  # already 6.0 bpw in stock
        return ("attn", 6)
    return None


def load_source_matrix_io(
    base: str, src_map: dict[str, str], open_cache: dict[str, object]
) -> tuple[torch.Tensor, bool]:
    """Load source matrix in [in, out] layout on CPU.
    Returns (tensor, is_bf16_large): BF16 for head (memory-saving), FP32 for MXFP8 dense layers.
    """
    def get_tensor(k: str) -> torch.Tensor:
        p = src_map[k]
        if p not in open_cache:
            if len(open_cache) > 8:
                open_cache.clear()
            open_cache[p] = safe_open(p, framework="pt", device="cpu")
        return open_cache[p].get_tensor(k)

    if base == "head":
        # head.weight is BF16 [vocab=129280, hidden=5120] -> transpose [5120, 129280] BF16 (1.32 GB)
        w_oi = get_tensor("head.weight")
        return w_oi.t().contiguous(), True

    if ".attn.wo_a.slice." in base:
        parent, slice_str = base.split(".slice.")
        sidx = int(slice_str)
        w_fp8 = get_tensor(f"{parent}.weight")
        s_ue8 = get_tensor(f"{parent}.scale")
        # Slice out-dim before dequantizing to avoid unnecessary work (each slice is 1024 = 32*32 rows!)
        assert sidx in range(8)
        r0, r1 = sidx * 1024, (sidx + 1) * 1024
        s0, s1 = r0 // 32, r1 // 32
        w_oi = dequant_fp8_ue8m0_32x32(w_fp8[r0:r1], s_ue8[s0:s1])
        return w_oi.t().contiguous(), False

    w_fp8 = get_tensor(f"{base}.weight")
    s_ue8 = get_tensor(f"{base}.scale")
    w_oi = dequant_fp8_ue8m0_32x32(w_fp8, s_ue8)
    return w_oi.t().contiguous(), False


def quantize_group(
    group_name: str,
    targets: list[tuple[str, int]],
    stock_dir: str,
    wmap: dict[str, str],
    src_map: dict[str, str],
    dev: torch.device,
    device_idx: int,
    ckpt_dir: str,
) -> tuple[str, list[dict]]:
    ckpt_st = os.path.join(ckpt_dir, f"group_{group_name}.safetensors")
    ckpt_meta = os.path.join(ckpt_dir, f"group_{group_name}.json")
    if os.path.isfile(ckpt_st) and os.path.isfile(ckpt_meta):
        meta = json.load(open(ckpt_meta))
        if len(meta) == len(targets):
            print(f"[{group_name}] Resuming from verified checkpoint ({len(targets)} matrices): {ckpt_st}", flush=True)
            return ckpt_st, meta

    out_tensors: dict[str, torch.Tensor] = {}
    stats: list[dict] = []
    open_cache: dict[str, object] = {}
    t_grp = time.time()

    for idx_i, (base, k_new) in enumerate(targets, 1):
        assert not is_protected_ablit_wob(base), f"FATAL: refused to touch protected abliterated tensor {base}!"
        t0 = time.time()

        shard_path = os.path.join(stock_dir, wmap[f"{base}.trellis"])
        with safe_open(shard_path, framework="pt", device="cpu") as f_st:
            st_trellis = f_st.get_tensor(f"{base}.trellis")
            st_suh = f_st.get_tensor(f"{base}.suh")
            st_svh = f_st.get_tensor(f"{base}.svh")
            st_mul1 = f_st.get_tensor(f"{base}.mul1")

        k_old = st_trellis.shape[-1] // 16
        assert st_trellis.shape[-1] == k_old * 16
        assert (st_mul1.item() & 0xFFFFFFFF) == EXPECTED_MUL1, f"{base}: unexpected stock mul1 {hex(st_mul1.item() & 0xFFFFFFFF)}"
        assert k_new > k_old, f"{base}: expected k_new ({k_new}) > k_old ({k_old})"

        w_src_cpu, is_bf16_large = load_source_matrix_io(base, src_map, open_cache)
        in_f, out_f = w_src_cpu.shape
        assert in_f == st_suh.shape[0] and out_f == st_svh.shape[0], (
            f"{base}: source shape {(in_f, out_f)} != stock {(st_suh.shape[0], st_svh.shape[0])}"
        )

        # 1. Self-check against stock EXL3 reconstruction BEFORE quantizing
        w_stock_half = reconstruct_exl3_half(
            st_trellis.to(dev), st_suh.to(dev), st_svh.to(dev), K=k_old
        )
        if is_bf16_large:
            stock_nmse = strip_nmse_bf16_vs_half(w_src_cpu, w_stock_half)
        else:
            w_stock_f32 = w_stock_half.float()
            w_ref_dev = w_src_cpu.to(dev)
            stock_nmse = ((w_stock_f32 - w_ref_dev).pow(2).sum() / w_ref_dev.pow(2).sum()).item()
            del w_stock_f32, w_ref_dev
        del w_stock_half, st_trellis, st_suh, st_svh
        torch.cuda.empty_cache()

        max_allowed_stock_nmse = {4: 0.025, 5: 0.010, 6: 0.005}.get(k_old, 0.05)
        if stock_nmse > max_allowed_stock_nmse:
            raise RuntimeError(
                f"SELF-CHECK FAILED on {base}: stock_nmse={stock_nmse:.6f} > {max_allowed_stock_nmse} "
                f"(possible transpose/slice/scale mismatch)! Aborting."
            )

        # 2. Quantize to K_new mul1 with apply_out_scales=True
        w_io = w_src_cpu.to(device=dev, dtype=torch.float32)
        if is_bf16_large:
            # Free 1.32 GB CPU BF16 copy during quantize_exl3; reload from NVMe in ~0.2s for post-check
            del w_src_cpu
            gc.collect()
        # exllamav3 moves matrices > 5e8 elements (head: 5120x129280 = 661.9M) to CPU before quantization,
        # where fallback_quant has a device-shadowing bug; passing H=I enters ldlq (mathematically equivalent
        # since L=I has zero off-diagonal error feedback) which streams CPU buffers cleanly.
        if in_f * out_f > 500_000_000:
            H_data = {
                "H": torch.eye(in_f, dtype=torch.float32, device=dev),
                "first_key": base,
                "count": 1,
                "finalized": False,
                "num_total": 1,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
                "device": dev,
            }
        else:
            H_data = {
                "H": torch.zeros(in_f, in_f, device="meta"),
                "first_key": base,
                "count": 0,
                "finalized": False,
                "num_total": 0,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
                "device": dev,
            }
        qa = {
            "K": k_new,
            "seed": idx_i,
            "devices": [device_idx],
            "device_ratios": None,
            "apply_out_scales": True,
            "mul1": True,
            "debug_dir": "/tmp/exl3_debug",
        }
        w_q, proxy_err, q_tensors = quantize_exl3(w_io, H_data, qa, True)
        del w_io, w_q
        torch.cuda.empty_cache()

        # 3. Verify shapes, dtypes, mul1 parity, and strict NMSE improvement
        exp_trellis_shape = [in_f // 16, out_f // 16, k_new * 16]
        q_trellis = q_tensors["trellis"].cpu().contiguous()
        q_suh = q_tensors["suh"].cpu().contiguous()
        q_svh = q_tensors["svh"].cpu().contiguous()
        q_mul1 = q_tensors["mul1"].cpu().contiguous()

        assert list(q_trellis.shape) == exp_trellis_shape and q_trellis.dtype == torch.int16, (
            f"{base}.trellis mismatch: {list(q_trellis.shape)}/{q_trellis.dtype} vs {exp_trellis_shape}/int16"
        )
        assert list(q_suh.shape) == [in_f] and q_suh.dtype == torch.float16
        assert list(q_svh.shape) == [out_f] and q_svh.dtype == torch.float16
        assert q_mul1.dtype == st_mul1.dtype and q_mul1.item() == st_mul1.item() and (q_mul1.item() & 0xFFFFFFFF) == EXPECTED_MUL1

        w_new_half = reconstruct_exl3_half(
            q_trellis.to(dev), q_suh.to(dev), q_svh.to(dev), K=k_new
        )
        if is_bf16_large:
            w_src_cpu, _ = load_source_matrix_io(base, src_map, open_cache)
            new_nmse = strip_nmse_bf16_vs_half(w_src_cpu, w_new_half)
        else:
            w_new_f32 = w_new_half.float()
            w_ref_dev = w_src_cpu.to(dev)
            new_nmse = ((w_new_f32 - w_ref_dev).pow(2).sum() / w_ref_dev.pow(2).sum()).item()
            del w_new_f32, w_ref_dev
        del w_new_half, q_tensors, w_src_cpu
        torch.cuda.empty_cache()

        if not (new_nmse < stock_nmse):
            raise RuntimeError(
                f"QUALITY SELF-CHECK FAILED on {base}: new_nmse={new_nmse:.6f} >= stock_nmse={stock_nmse:.6f}!"
            )

        out_tensors[f"{base}.trellis"] = q_trellis
        out_tensors[f"{base}.suh"] = q_suh
        out_tensors[f"{base}.svh"] = q_svh
        out_tensors[f"{base}.mul1"] = q_mul1

        ratio = stock_nmse / max(new_nmse, 1e-12)
        dt = time.time() - t0
        stats.append({
            "name": base,
            "group": group_name,
            "in_features": in_f,
            "out_features": out_f,
            "k_old": k_old,
            "k_new": k_new,
            "stock_nmse": round(stock_nmse, 7),
            "new_nmse": round(new_nmse, 7),
            "nmse_reduction_x": round(ratio, 2),
            "proxy_err": round(float(proxy_err), 7),
            "seconds": round(dt, 2),
        })
        if idx_i <= 3 or idx_i == len(targets) or idx_i % 20 == 0:
            print(
                f"[{group_name} {idx_i:3d}/{len(targets)}] {base}: K {k_old}->{k_new} "
                f"nmse {stock_nmse:.6f} -> {new_nmse:.6f} ({ratio:.2f}x better, {dt:.2f}s)",
                flush=True,
            )

    open_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(ckpt_dir, exist_ok=True)
    save_file(
        out_tensors,
        ckpt_st,
        metadata={
            "group": group_name,
            "codebook": "mul1",
            "apply_out_scales": "true",
            "ablit_l10_35_wo_b_untouched": "true",
        },
    )
    with open(ckpt_meta, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    mean_stock = sum(s["stock_nmse"] for s in stats) / len(stats)
    mean_new = sum(s["new_nmse"] for s in stats) / len(stats)
    print(
        f"[{group_name}] DONE {len(targets)} matrices in {time.time() - t_grp:.1f}s | "
        f"mean NMSE {mean_stock:.6f} -> {mean_new:.6f} ({mean_stock / mean_new:.2f}x reduction)",
        flush=True,
    )
    del out_tensors
    gc.collect()
    return ckpt_st, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock-dir", required=True, help="Existing EXL3 checkpoint directory (stock or ablit)")
    ap.add_argument("--source-dense-dir", required=True, help="Directory with extracted MXFP8 dense_model-*.safetensors")
    ap.add_argument("--head-shard", required=True, help="Official BF16 shard containing head.weight (model-00043)")
    ap.add_argument("--out", required=True, help="Final merged safetensors overlay output path")
    ap.add_argument("--meta-out", default=None, help="JSON fidelity report output path")
    ap.add_argument("--ckpt-dir", default="/tmp/high_iq_ckpt", help="Per-group checkpoint directory")
    ap.add_argument("--groups", default="head,mtp,shared,attn", help="Comma-separated groups to quantize")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = ap.parse_args()

    wanted_groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    for g in wanted_groups:
        assert g in ("head", "mtp", "shared", "attn"), f"Unknown group: {g}"

    idx = json.load(open(os.path.join(args.stock_dir, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    src_map = index_source_dense(args.source_dense_dir, args.head_shard)
    dev = torch.device("cuda", args.device)

    # Discover all non-routed EXL3 bases and partition by group, strictly excluding L10..35 wo_b
    exl3_bases = sorted({k[:-len(".trellis")] for k in wmap if k.endswith(".trellis") and ".experts." not in k})
    by_group: dict[str, list[tuple[str, int]]] = {"head": [], "mtp": [], "shared": [], "attn": []}
    skipped_ablit = 0
    for b in exl3_bases:
        if is_protected_ablit_wob(b):
            skipped_ablit += 1
            continue
        cls = classify_group(b)
        if cls is not None:
            grp, k_new = cls
            by_group[grp].append((b, k_new))

    assert skipped_ablit == 26, f"Expected 26 protected L10..35 attn.wo_b matrices, found {skipped_ablit}"
    print(
        f"Discovered targets: head={len(by_group['head'])}, mtp={len(by_group['mtp'])}, "
        f"shared={len(by_group['shared'])}, attn={len(by_group['attn'])} | "
        f"protected L10..35 wo_b untouched={skipped_ablit}",
        flush=True,
    )

    t_all = time.time()
    all_stats: list[dict] = []
    ckpt_files: list[str] = []
    group_summary: dict[str, dict] = {}

    for grp in wanted_groups:
        st_path, gstats = quantize_group(
            grp, by_group[grp], args.stock_dir, wmap, src_map, dev, args.device, args.ckpt_dir
        )
        ckpt_files.append(st_path)
        all_stats.extend(gstats)
        ms = sum(s["stock_nmse"] for s in gstats) / len(gstats)
        mn = sum(s["new_nmse"] for s in gstats) / len(gstats)
        extra_bytes = sum(
            (s["in_features"] * s["out_features"] * (s["k_new"] - s["k_old"])) // 8
            for s in gstats
        )
        group_summary[grp] = {
            "matrices": len(gstats),
            "tensors": len(gstats) * 4,
            "k_old": sorted({s["k_old"] for s in gstats}),
            "k_new": sorted({s["k_new"] for s in gstats}),
            "mean_stock_nmse": round(ms, 7),
            "mean_new_nmse": round(mn, 7),
            "mean_nmse_reduction_x": round(ms / mn, 2),
            "extra_bytes_total": extra_bytes,
            "extra_mib_tp2_rank": round(extra_bytes / (2 * 1024 * 1024), 2),
        }

    # Merge all verified group checkpoints into one modular safetensors overlay
    print(f"Merging {len(ckpt_files)} verified group checkpoints into {args.out} ...", flush=True)
    merged: dict[str, torch.Tensor] = {}
    for cp in ckpt_files:
        with safe_open(cp, framework="pt", device="cpu") as f:
            for k in f.keys():
                assert not is_protected_ablit_wob(k.rsplit(".", 1)[0]), f"Protected key leaked: {k}"
                merged[k] = f.get_tensor(k)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(
        merged,
        args.out,
        metadata={
            "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "recipe": "high-iq-selective-bpw-overlay-head-k8-mtp-shared-attn-k6-mul1",
            "codebook": "mul1",
            "apply_out_scales": "true",
            "ablit_l10_35_wo_b_untouched": "true",
            "groups": ",".join(wanted_groups),
        },
    )
    meta_path = args.meta_out or os.path.join(
        os.path.dirname(os.path.abspath(args.out)), "EXL3_HIGH_IQ_META.json"
    )
    meta = {
        "recipe": "deepseek-v41-flash-1214-exl3-mul1-high-iq-selective-bpw-overlay",
        "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "codebook": "mul1",
        "mul1_magic": hex(EXPECTED_MUL1),
        "apply_out_scales": True,
        "ablit_l10_35_wo_b_untouched": True,
        "groups": group_summary,
        "n_matrices": len(all_stats),
        "n_tensors": len(merged),
        "total_seconds": round(time.time() - t_all, 1),
        "stats": all_stats,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"ALL DONE in {time.time() - t_all:.1f}s! Saved {args.out} ({len(merged)} tensors) and {meta_path}", flush=True)


if __name__ == "__main__":
    main()
