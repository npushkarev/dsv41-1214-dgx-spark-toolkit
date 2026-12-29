#!/usr/bin/env python3
"""Streaming Variable-K2 (Integer + Half-Bit) EXL3 Overlay Grafter for DeepSeek-V4.1-Flash-1214.

Supports grafting one or more EXL3 mul1 overlays (including half-bit trellis upgrades such as
2.5 -> 3.0 bpw [k2 5->6, dim 40->48], 2.5/3.0 -> 3.5 bpw [k2 5/6->7, dim 40/48->56], and
drowzeys lambda=3.5 L10..35 wo_b 5.0 -> 6.0 bpw [k2 10->12, dim 80->96]) onto an existing EXL3
sharded checkpoint while:
  - Streaming ONE base shard at a time (low peak RAM ~6 GiB even when grafting 14 expert layers).
  - Supporting half-bit trellis widths (`trellis.shape[2] % 8 == 0`, `k2 = shape[2] // 8`).
  - Strictly protecting `layers.10..35.attn.wo_b` (drowzeys lambda=3.5 abliteration): refuses to
    overwrite unless BOTH `--allow-drowzeys-wob` is set AND overlay metadata proves
    `ablit_source == "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"` and `ablit_lambda == "3.5"`.
  - Verifying `.suh`, `.svh`, `.mul1 == 0x83dcd12d`, dtype, and tile shapes on every tensor.
  - Hardlinking untouched shards (zero extra disk for unchanged layers) and updating
    `model.safetensors.index.json` `metadata.total_size` accurately.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import shutil
import struct
from collections import defaultdict

ABLIT_MIN_LAYER = 10
ABLIT_MAX_LAYER = 35
EXPECTED_MUL1 = 0x83DCD12D
DROWZEYS_SOURCE_ID = "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"
# Valid EXL3 mul1 half-bit widths supported by TensorFold (1.5..7.0, 8.0 bpw)
VALID_K2 = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16}


def read_st_header(path: str) -> tuple[dict, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", {}) or {}
    return hdr, meta


def link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def is_ablit_wob(key: str) -> bool:
    base = key.rsplit(".", 1)[0]
    if base.startswith("layers.") and base.endswith(".attn.wo_b"):
        lid = int(base.split(".")[1])
        return ABLIT_MIN_LAYER <= lid <= ABLIT_MAX_LAYER
    return False


def collect_overlay_files(overlays: list[str], overlay_dir: str | None) -> list[str]:
    files: list[str] = list(overlays)
    if overlay_dir:
        files.extend(sorted(glob.glob(os.path.join(overlay_dir, "*.safetensors"))))
    return list(dict.fromkeys(os.path.abspath(p) for p in files))


def graft(
    src: str,
    overlay_files: list[str],
    dst: str,
    *,
    force: bool = False,
    dry_run: bool = False,
    allow_drowzeys_wob: bool = False,
) -> dict:
    index_path = os.path.join(src, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    wmap = index["weight_map"]

    if not overlay_files:
        raise SystemExit("No overlay .safetensors files supplied (pass --overlay and/or --overlay-dir)")

    # Phase 1: Header-only index of all overlays (tiny RAM, <20 MiB)
    key_to_overlay: dict[str, tuple[str, dict, dict]] = {}
    by_shard: dict[str, list[str]] = defaultdict(list)
    for ov_path in overlay_files:
        hdr, meta = read_st_header(ov_path)
        for k, info in hdr.items():
            if is_ablit_wob(k):
                if not allow_drowzeys_wob:
                    raise ValueError(
                        f"Refused to overwrite protected abliterated tensor {k} in {ov_path} "
                        f"(pass --allow-drowzeys-wob for verified drowzeys lambda=3.5 K=6 upgrades)"
                    )
                if meta.get("ablit_source") != DROWZEYS_SOURCE_ID or meta.get("ablit_lambda") != "3.5":
                    raise ValueError(
                        f"Refused to overwrite {k}: overlay {ov_path} lacks verified drowzeys lambda=3.5 metadata "
                        f"(got ablit_source={meta.get('ablit_source')!r}, ablit_lambda={meta.get('ablit_lambda')!r})"
                    )
            if k not in wmap:
                raise KeyError(f"Overlay key not in base checkpoint index: {k} (from {ov_path})")
            if k in key_to_overlay:
                prev_path, prev_info, _ = key_to_overlay[k]
                if k.endswith(".trellis") and info["shape"][2] <= prev_info["shape"][2]:
                    continue
            key_to_overlay[k] = (ov_path, info, meta)

    for k in sorted(key_to_overlay):
        by_shard[wmap[k]].append(k)

    if not dry_run:
        if os.path.exists(dst):
            if not force:
                raise SystemExit(f"Destination exists: {dst} (pass --force to replace)")
            shutil.rmtree(dst)
        os.makedirs(dst, exist_ok=True)

    bpw_upgrades: dict[str, int] = defaultdict(int)
    delta_bytes = 0
    rewritten = 0

    if dry_run:
        for entry in sorted(by_shard):
            src_p = os.path.join(src, entry)
            sh_hdr, _ = read_st_header(src_p)
            for k in by_shard[entry]:
                ov_path, rep_info, _ = key_to_overlay[k]
                orig_info = sh_hdr[k]
                if orig_info["dtype"] != rep_info["dtype"]:
                    raise ValueError(f"Dtype mismatch on {k}: {rep_info['dtype']} vs {orig_info['dtype']}")
                if k.endswith(".trellis"):
                    osh, rsh = orig_info["shape"], rep_info["shape"]
                    if len(osh) != 3 or len(rsh) != 3 or osh[:2] != rsh[:2]:
                        raise ValueError(f"Trellis tile shape mismatch on {k}: {rsh} vs {osh}")
                    if rsh[2] % 8 != 0 or (rsh[2] // 8) not in VALID_K2:
                        raise ValueError(f"Invalid EXL3 half-bit trellis width on {k}: {rsh}")
                    k2_old, k2_new = osh[2] // 8, rsh[2] // 8
                    bpw_upgrades[f"{k2_old/2:g}b->{k2_new/2:g}b"] += 1
                else:
                    if orig_info["shape"] != rep_info["shape"]:
                        raise ValueError(f"Shape mismatch on {k}: {rep_info['shape']} vs {orig_info['shape']}")
                orig_nb = orig_info["data_offsets"][1] - orig_info["data_offsets"][0]
                rep_nb = rep_info["data_offsets"][1] - rep_info["data_offsets"][0]
                delta_bytes += rep_nb - orig_nb
            rewritten += 1
            print(f"Verified (dry-run) {entry} ({len(by_shard[entry])} tensors)", flush=True)
    else:
        from safetensors import safe_open
        from safetensors.torch import save_file

        for entry in sorted(os.listdir(src)):
            src_p = os.path.join(src, entry)
            dst_p = os.path.join(dst, entry)
            if os.path.isdir(src_p):
                shutil.copytree(src_p, dst_p, copy_function=link_or_copy)
                continue
            if entry == "model.safetensors.index.json":
                continue

            if entry in by_shard:
                needed_ovs: dict[str, list[str]] = defaultdict(list)
                for k in by_shard[entry]:
                    needed_ovs[key_to_overlay[k][0]].append(k)
                ov_tensors = {}
                for ov_p, ks in needed_ovs.items():
                    with safe_open(ov_p, framework="pt", device="cpu") as f_ov:
                        for k in ks:
                            ov_tensors[k] = f_ov.get_tensor(k)

                shard_tensors = {}
                with safe_open(src_p, framework="pt", device="cpu") as f_sh:
                    shard_meta = f_sh.metadata() or {}
                    for k in f_sh.keys():
                        if k in ov_tensors:
                            orig = f_sh.get_tensor(k)
                            rep = ov_tensors[k]
                            if orig.dtype != rep.dtype:
                                raise ValueError(f"Dtype mismatch on {k}: {rep.dtype} vs {orig.dtype}")
                            if k.endswith(".trellis"):
                                if len(orig.shape) != 3 or len(rep.shape) != 3 or orig.shape[:2] != rep.shape[:2]:
                                    raise ValueError(f"Trellis tile mismatch on {k}: {rep.shape} vs {orig.shape}")
                                if rep.shape[2] % 8 != 0 or (rep.shape[2] // 8) not in VALID_K2:
                                    raise ValueError(f"Invalid EXL3 half-bit trellis width on {k}: {rep.shape}")
                                k2_old, k2_new = orig.shape[2] // 8, rep.shape[2] // 8
                                bpw_upgrades[f"{k2_old/2:g}b->{k2_new/2:g}b"] += 1
                            else:
                                if orig.shape != rep.shape:
                                    raise ValueError(f"Shape mismatch on {k}: {rep.shape} vs {orig.shape}")
                            if k.endswith(".mul1") and orig.numel() == 1:
                                if orig.item() != rep.item() or (rep.item() & 0xFFFFFFFF) != EXPECTED_MUL1:
                                    raise ValueError(f"Codebook .mul1 mismatch on {k}: {rep.item()} vs {orig.item()}")
                            delta_bytes += rep.numel() * rep.element_size() - orig.numel() * orig.element_size()
                            shard_tensors[k] = rep
                        else:
                            shard_tensors[k] = f_sh.get_tensor(k)
                save_file(shard_tensors, dst_p, metadata=shard_meta)
                del shard_tensors, ov_tensors
                gc.collect()
                rewritten += 1
                print(f"Rewrote {entry} ({len(by_shard[entry])} tensors)", flush=True)
            else:
                link_or_copy(src_p, dst_p)

        if "metadata" in index and isinstance(index["metadata"], dict) and "total_size" in index["metadata"]:
            index["metadata"]["total_size"] = int(index["metadata"]["total_size"]) + delta_bytes
        with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)

    meta = {
        "base": os.path.abspath(src),
        "overlays": [os.path.basename(p) for p in overlay_files],
        "n_edited_tensors": len(key_to_overlay),
        "n_edited_matrices": sum(bpw_upgrades.values()),
        "bpw_upgrades": dict(sorted(bpw_upgrades.items())),
        "delta_bytes": delta_bytes,
        "delta_mib_tp2_rank": round(delta_bytes / (2 * 1024 * 1024), 2),
        "delta_gib_tp2_rank": round(delta_bytes / (2 * 1024**3), 3),
        "rewritten_shards": rewritten,
        "drowzeys_wob_upgraded": allow_drowzeys_wob and any(is_ablit_wob(k) for k in key_to_overlay),
    }
    if not dry_run:
        with open(os.path.join(dst, "MAX_IQ_META.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    verb = "Dry-run OK" if dry_run else "Grafted"
    print(
        f"{verb}: {meta['n_edited_tensors']:,} tensors ({meta['n_edited_matrices']:,} matrices, "
        f"+{meta['delta_mib_tp2_rank']:.1f} MiB/rank = +{meta['delta_gib_tp2_rank']:.3f} GiB/rank TP=2, "
        f"upgrades={meta['bpw_upgrades']}) across {rewritten} shards"
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        default="/srv/dsv41-hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-ablit-high-iq",
        help="Base EXL3 checkpoint directory",
    )
    ap.add_argument("--overlay", action="append", default=[], help="Overlay .safetensors file (repeatable)")
    ap.add_argument("--overlay-dir", default=None, help="Directory containing *.safetensors overlays")
    ap.add_argument("--dst", required=True, help="Output grafted checkpoint directory")
    ap.add_argument("--force", action="store_true", help="Replace existing --dst")
    ap.add_argument("--dry-run", action="store_true", help="Validate headers and compute exact RAM deltas")
    ap.add_argument(
        "--allow-drowzeys-wob",
        action="store_true",
        help="Allow upgrading L10..35 attn.wo_b from verified drowzeys lambda=3.5 overlay metadata",
    )
    args = ap.parse_args()
    ov_files = collect_overlay_files(args.overlay, args.overlay_dir)
    graft(
        args.src,
        ov_files,
        args.dst,
        force=args.force,
        dry_run=args.dry_run,
        allow_drowzeys_wob=args.allow_drowzeys_wob,
    )


if __name__ == "__main__":
    main()
