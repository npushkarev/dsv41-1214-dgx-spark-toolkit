#!/usr/bin/env python3
"""Graft a High-IQ Selective Bpw EXL3 safetensors overlay onto a stock or abliterated
DeepSeek-V4.1-Flash-1214 EXL3 mul1 sharded checkpoint.

Unlike fixed-bitwidth overlays, this grafter supports EXL3 bitwidth upgrades where
`<base>.trellis` changes its last dimension from `K_old * 16` to `K_new * 16`
(e.g. head 6->8 bpw, MTP drafter 4->6 bpw, shared_experts/attn 5->6 bpw), while:
  - Strictly verifying `.suh`, `.svh`, `.mul1` shapes, dtypes, and codebook parity (0x83dcd12d).
  - Strictly protecting `layers.10..35.attn.wo_b` (drowzeys lambda=3.5 abliteration) by default.
  - Supporting selective group subsets (`--groups head,mtp` or `--groups all`) from one overlay file.
  - Hardlinking all untouched shards and files (zero extra disk for unchanged ~190 GiB routed experts)
    and updating `model.safetensors.index.json` `metadata.total_size` accurately.
"""
import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from safetensors import safe_open
from safetensors.torch import save_file


ABLIT_MIN_LAYER = 10
ABLIT_MAX_LAYER = 35
VALID_K = {2, 3, 4, 5, 6, 7, 8}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def is_protected_ablit_wob(key: str) -> bool:
    base = key.rsplit(".", 1)[0]
    if base.startswith("layers.") and base.endswith(".attn.wo_b"):
        lid = int(base.split(".")[1])
        return ABLIT_MIN_LAYER <= lid <= ABLIT_MAX_LAYER
    return False


def key_group(key: str) -> str:
    base = key.rsplit(".", 1)[0]
    if base == "head":
        return "head"
    if base.startswith("mtp."):
        return "mtp"
    if ".ffn.shared_experts." in base:
        return "shared"
    if base.startswith("layers.") and ".attn." in base:
        return "attn"
    return "other"


def graft(
    src: str,
    overlay: str,
    dst: str,
    *,
    groups: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    expected_sha256: str | None = None,
    allow_ablit_wob: bool = False,
) -> dict:
    if expected_sha256:
        got_sha = sha256_file(overlay)
        if got_sha.lower() != expected_sha256.lower():
            raise ValueError(
                f"Overlay SHA-256 mismatch: got {got_sha}, expected {expected_sha256}"
            )

    index_path = os.path.join(src, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    wmap = index["weight_map"]

    wanted = None if (not groups or "all" in groups) else set(groups)
    with safe_open(overlay, framework="pt", device="cpu") as f_ov:
        all_keys = list(f_ov.keys())
        ov_keys = [k for k in all_keys if wanted is None or key_group(k) in wanted]
        if not ov_keys:
            raise ValueError(f"No matching overlay tensors for groups={groups}: {overlay}")

        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in ov_keys:
            if not allow_ablit_wob and is_protected_ablit_wob(k):
                raise ValueError(
                    f"Refused to overwrite protected abliterated tensor {k} (pass --allow-ablit-wo-b to override)"
                )
            if k not in wmap:
                raise KeyError(f"Overlay key not found in checkpoint index: {k}")
            by_shard[wmap[k]].append(k)
        ov_tensors = {k: f_ov.get_tensor(k) for k in ov_keys}

    if not dry_run:
        if os.path.exists(dst):
            if not force:
                raise SystemExit(
                    f"Destination already exists: {dst} (pass --force to replace)"
                )
            shutil.rmtree(dst)
        os.makedirs(dst, exist_ok=True)

    rewritten = 0
    bpw_upgrades: dict[str, int] = defaultdict(int)
    delta_bytes = 0

    for entry in sorted(os.listdir(src)):
        src_p = os.path.join(src, entry)
        dst_p = os.path.join(dst, entry)
        if os.path.isdir(src_p):
            if not dry_run:
                shutil.copytree(src_p, dst_p, copy_function=link_or_copy)
            continue

        if entry == "model.safetensors.index.json":
            continue  # written last with updated total_size

        if entry in by_shard:
            shard_tensors = {}
            with safe_open(src_p, framework="pt", device="cpu") as f_sh:
                shard_meta = f_sh.metadata() or {}
                for k in f_sh.keys():
                    if k in ov_tensors:
                        orig = f_sh.get_tensor(k)
                        rep = ov_tensors[k]
                        if orig.dtype != rep.dtype:
                            raise ValueError(
                                f"Dtype mismatch on {k}: overlay={rep.dtype} vs base={orig.dtype}"
                            )
                        if k.endswith(".trellis"):
                            if len(orig.shape) != 3 or len(rep.shape) != 3 or orig.shape[:2] != rep.shape[:2]:
                                raise ValueError(
                                    f"Trellis tile shape mismatch on {k}: overlay={rep.shape} vs base={orig.shape}"
                                )
                            if rep.shape[2] % 16 != 0 or (rep.shape[2] // 16) not in VALID_K:
                                raise ValueError(
                                    f"Invalid EXL3 trellis width on {k}: shape={rep.shape}"
                                )
                            k_old = orig.shape[2] // 16
                            k_new = rep.shape[2] // 16
                            bpw_upgrades[f"K{k_old}->K{k_new}"] += 1
                        else:
                            if orig.shape != rep.shape:
                                raise ValueError(
                                    f"Shape mismatch on {k}: overlay={rep.shape} vs base={orig.shape}"
                                )
                        if k.endswith(".mul1") and orig.numel() == 1 and orig.item() != rep.item():
                            raise ValueError(
                                f"Codebook .mul1 mismatch on {k}: overlay={rep.item()} vs base={orig.item()}"
                            )
                        delta_bytes += rep.numel() * rep.element_size() - orig.numel() * orig.element_size()
                        if not dry_run:
                            shard_tensors[k] = rep
                    elif not dry_run:
                        shard_tensors[k] = f_sh.get_tensor(k)
            if not dry_run:
                save_file(shard_tensors, dst_p, metadata=shard_meta)
            rewritten += 1
            verb = "Verified (dry-run)" if dry_run else "Rewrote"
            print(f"{verb} {entry} ({len(by_shard[entry])} tensors)", flush=True)
        elif not dry_run:
            link_or_copy(src_p, dst_p)

    # Update index total_size cleanly
    if not dry_run:
        if "metadata" in index and isinstance(index["metadata"], dict) and "total_size" in index["metadata"]:
            index["metadata"]["total_size"] = int(index["metadata"]["total_size"]) + delta_bytes
        with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)

    applied_groups = sorted({key_group(k) for k in ov_keys})
    meta = {
        "base": os.path.abspath(src),
        "overlay": os.path.basename(overlay),
        "groups": applied_groups,
        "n_edited_tensors": len(ov_keys),
        "n_edited_matrices": sum(bpw_upgrades.values()),
        "bpw_upgrades": dict(sorted(bpw_upgrades.items())),
        "delta_bytes": delta_bytes,
        "delta_mib_tp2_rank": round(delta_bytes / (2 * 1024 * 1024), 2),
        "rewritten_shards": rewritten,
        "ablit_l10_35_wo_b_untouched": not allow_ablit_wob,
    }
    if not dry_run:
        with open(os.path.join(dst, "HIGH_IQ_META.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(
            f"Grafted {len(ov_keys)} tensors ({meta['n_edited_matrices']} matrices, "
            f"+{meta['delta_mib_tp2_rank']:.1f} MiB/rank TP=2) into {dst} (rewrote {rewritten} shards)"
        )
    else:
        print(
            f"Dry-run OK: {len(ov_keys)} tensors ({meta['n_edited_matrices']} matrices, "
            f"+{meta['delta_mib_tp2_rank']:.1f} MiB/rank TP=2) verified across {rewritten} shards"
        )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Base EXL3 checkpoint directory (stock or ablit)")
    ap.add_argument("--overlay", required=True, help="High-IQ EXL3 safetensors overlay file")
    ap.add_argument("--dst", required=True, help="Output grafted checkpoint directory")
    ap.add_argument(
        "--groups",
        default="all",
        help="Comma-separated groups to graft: all, or subset of head,mtp,shared,attn (default: all)",
    )
    ap.add_argument("--force", action="store_true", help="Remove existing --dst before grafting")
    ap.add_argument("--dry-run", action="store_true", help="Validate without writing files")
    ap.add_argument("--verify-sha256", default=None, help="Optional expected SHA-256 hex digest of --overlay")
    ap.add_argument(
        "--allow-ablit-wo-b",
        action="store_true",
        help="Allow overwriting layers.10..35.attn.wo_b (off by default to protect abliteration)",
    )
    args = ap.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    graft(
        args.src,
        args.overlay,
        args.dst,
        groups=groups,
        force=args.force,
        dry_run=args.dry_run,
        expected_sha256=args.verify_sha256,
        allow_ablit_wob=args.allow_ablit_wo_b,
    )


if __name__ == "__main__":
    main()
