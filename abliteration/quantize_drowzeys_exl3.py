#!/usr/bin/env python3
"""Requantize drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo (FP8 E4M3 + UE8M0 32x32,
26 attn.wo_b matrices L10..35) to EXL3 5.0 bpw mul1 (K=5, apply_out_scales=True)
matching Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw 1:1.

Built-in mathematical self-checks:
  1. Dequantizes stock EXL3 L10..35 wo_b via exllamav3_ext.reconstruct_had_slice and checks
     rel_fro(W_drowzeys, W_stock) on every layer (aborts if outside [0.015, 0.12]).
  2. Verifies roundtrip_nmse(W_q, W_drowzeys) < 0.005 (typical ~0.00115) on every layer.
  3. Verifies exact shapes, dtypes, and mul1=0x83dcd12d against stock EXL3 headers.
"""
import argparse
import json
import os
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3


def dequant_fp8_ue8m0_32x32(weight_fp8: torch.Tensor, scale_ue8m0: torch.Tensor) -> torch.Tensor:
    """Exact OCP MXFP8 E4M3 + UE8M0 32x32 block dequantization -> float32 [5120, 8192]."""
    w = weight_fp8.to(torch.float32)
    raw = scale_ue8m0.view(torch.uint8).to(torch.int32)
    exp = raw - 127
    s = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    assert w.shape[0] == s.shape[0] * 32 and w.shape[1] == s.shape[1] * 32, (w.shape, s.shape)
    s_full = s.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return (w * s_full).contiguous()


def reconstruct_exl3_io(
    trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor, K: int = 5
) -> torch.Tensor:
    """Reconstruct EXL3 mul1 matrix into original basis [in_features=8192, out_features=5120] float32."""
    in_f = suh.shape[0]
    out_f = svh.shape[0]
    w_half = torch.empty((in_f, out_f), dtype=torch.float16, device=trellis.device)
    ext.reconstruct_had_slice(w_half, trellis, suh, svh, K, False, True, 0)
    return w_half.float()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fp8-overlay",
        required=True,
        help="Path to wo_b_l10_35_1214.safetensors from drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo",
    )
    ap.add_argument(
        "--stock-dir",
        required=True,
        help="Path to stock Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw directory",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Output EXL3 safetensors overlay path (e.g. exl3_wo_b_l10_35_drowzeys.safetensors)",
    )
    ap.add_argument(
        "--meta-out",
        default=None,
        help="Optional JSON metadata output path (defaults to <out_dir>/EXL3_DROWZEYS_META.json)",
    )
    ap.add_argument("--bits", type=int, default=5, help="EXL3 K bits per weight (default: 5)")
    ap.add_argument("--min-layer", type=int, default=10, help="First abliterated layer (default: 10)")
    ap.add_argument("--max-layer", type=int, default=35, help="Last abliterated layer inclusive (default: 35)")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index (default: 0)")
    args = ap.parse_args()

    meta_path = args.meta_out or os.path.join(
        os.path.dirname(os.path.abspath(args.out)), "EXL3_DROWZEYS_META.json"
    )
    idx = json.load(open(os.path.join(args.stock_dir, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    dev = torch.device("cuda", args.device)

    out_tensors = {}
    stats = []
    t_all = time.time()

    with safe_open(args.fp8_overlay, framework="pt", device="cpu") as f_fp8:
        for layer in range(args.min_layer, args.max_layer + 1):
            t0 = time.time()
            base = f"layers.{layer}.attn.wo_b"
            w_fp8 = f_fp8.get_tensor(f"{base}.weight")
            s_ue8 = f_fp8.get_tensor(f"{base}.scale")

            # Dequantize [out=5120, in=8192] -> transpose to [in=8192, out=5120] for EXL3
            w_oi = dequant_fp8_ue8m0_32x32(w_fp8, s_ue8)
            w_io = w_oi.t().contiguous().to(dev)

            shard_file = os.path.join(args.stock_dir, wmap[f"{base}.trellis"])
            with safe_open(shard_file, framework="pt", device="cpu") as f_st:
                st_trellis = f_st.get_tensor(f"{base}.trellis").to(dev)
                st_suh = f_st.get_tensor(f"{base}.suh").to(dev)
                st_svh = f_st.get_tensor(f"{base}.svh").to(dev)
                st_mul1 = f_st.get_tensor(f"{base}.mul1")
                st_shapes = {
                    "trellis": (list(st_trellis.shape), st_trellis.dtype),
                    "suh": (list(st_suh.shape), st_suh.dtype),
                    "svh": (list(st_svh.shape), st_svh.dtype),
                    "mul1": (list(st_mul1.shape), st_mul1.dtype),
                }

            w_stock_io = reconstruct_exl3_io(st_trellis, st_suh, st_svh, K=args.bits)
            rel_fro_fp32 = (torch.linalg.norm(w_io - w_stock_io) / torch.linalg.norm(w_stock_io)).item()
            if not (0.015 <= rel_fro_fp32 <= 0.12):
                raise RuntimeError(
                    f"SELF-CHECK FAILED on L{layer}: rel_fro(drowzeys_fp32, stock_exl3) = {rel_fro_fp32:.5f} "
                    f"(expected ~0.05..0.08)! Aborting before writing!"
                )

            H_data = {
                "H": torch.zeros(w_io.shape[0], w_io.shape[0], device="meta"),
                "first_key": base,
                "count": 0,
                "finalized": False,
                "num_total": 0,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
                "device": dev,
            }
            qa = {
                "K": args.bits,
                "seed": layer,
                "devices": [args.device],
                "device_ratios": None,
                "apply_out_scales": True,
                "mul1": True,
                "debug_dir": "/tmp/exl3_debug",
            }
            # Clone before quantize_exl3 because it mutates input tensor in-place
            w_ref = w_io.clone()
            w_q, proxy_err, q_tensors = quantize_exl3(w_io, H_data, qa, True)

            for part in ("trellis", "suh", "svh", "mul1"):
                got = q_tensors[part].cpu().contiguous()
                exp_shape, exp_dtype = st_shapes[part]
                assert list(got.shape) == exp_shape and got.dtype == exp_dtype, (
                    f"L{layer}.{part} mismatch: got {list(got.shape)}/{got.dtype} vs stock {exp_shape}/{exp_dtype}"
                )
                if part == "mul1":
                    assert got.item() == st_mul1.item(), f"mul1 scalar mismatch: {got.item()} vs {st_mul1.item()}"
                out_tensors[f"{base}.{part}"] = got

            w_q_rec = reconstruct_exl3_io(
                q_tensors["trellis"].to(dev),
                q_tensors["suh"].to(dev),
                q_tensors["svh"].to(dev),
                K=args.bits,
            )
            rt_nmse = ((w_q_rec - w_ref).pow(2).sum() / w_ref.pow(2).sum()).item()
            rel_fro_q = (torch.linalg.norm(w_q_rec - w_stock_io) / torch.linalg.norm(w_stock_io)).item()
            assert rt_nmse < 0.005, f"L{layer} roundtrip_nmse too high: {rt_nmse:.6f}"

            dt = time.time() - t0
            stats.append({
                "layer": layer,
                "rel_fro_fp32": round(rel_fro_fp32, 5),
                "rel_fro_exl3": round(rel_fro_q, 5),
                "proxy_err": round(float(proxy_err), 6),
                "roundtrip_nmse": round(rt_nmse, 6),
                "seconds": round(dt, 2),
            })
            print(
                f"L{layer:02d}: rel_fro(fp32)={rel_fro_fp32:.5f} rel_fro(exl3)={rel_fro_q:.5f} "
                f"proxy={float(proxy_err):.6f} rt_nmse={rt_nmse:.6f} ({dt:.1f}s)",
                flush=True,
            )

            del w_io, w_ref, w_stock_io, w_q, w_q_rec, st_trellis, st_suh, st_svh, q_tensors
            torch.cuda.empty_cache()

    mean_rel_fro = sum(s["rel_fro_exl3"] for s in stats) / len(stats)
    mean_rt_nmse = sum(s["roundtrip_nmse"] for s in stats) / len(stats)
    n_layers = args.max_layer - args.min_layer + 1
    assert len(out_tensors) == n_layers * 4

    print(f"\nALL {n_layers} LAYERS QUANTIZED & VERIFIED in {time.time() - t_all:.1f}s!")
    print(f"mean_rel_fro={mean_rel_fro:.5f}  mean_roundtrip_nmse={mean_rt_nmse:.6f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(
        out_tensors,
        args.out,
        metadata={
            "source": "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo",
            "method": f"keys-l{args.min_layer}-{args.max_layer}-wo_b-lambda3.5-exl3-mul1-k{args.bits}",
            "K": str(args.bits),
            "codebook": "mul1",
            "apply_out_scales": "true",
        },
    )
    meta = {
        "method": "miaailab-dsv41flash-1214-exl3-2.9bpw-wo_b-l10-35-drowzeys-diablo",
        "source": "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo",
        "recipe": "Keys 5120-d rank-1 lambda=3.5 k=1, EXL3 mul1 K=5 requant, MTP/L0-9/L36-39 stock",
        "lambda_attn": 3.5,
        "min_layer": args.min_layer,
        "max_layer": args.max_layer,
        "codebook": "mul1",
        "K": args.bits,
        "apply_out_scales": True,
        "n_tensors": len(out_tensors),
        "mean_rel_fro": round(mean_rel_fro, 5),
        "mean_roundtrip_nmse": round(mean_rt_nmse, 6),
        "stats": stats,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved:", args.out, "and", meta_path)


if __name__ == "__main__":
    main()
