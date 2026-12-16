#!/usr/bin/env python3
"""Graft an EXL3 wo_b safetensors overlay onto a stock EXL3 sharded checkpoint.

Untouched shards and auxiliary files are hardlinked into --dst (falling back to
copy2 across filesystems) so disk usage only grows by the modified shards
(26/41 shards for layers 10..35).
"""
import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from safetensors import safe_open
from safetensors.torch import save_file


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


def graft(
    src: str,
    overlay: str,
    dst: str,
    *,
    force: bool = False,
    dry_run: bool = False,
    expected_sha256: str | None = None,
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

    with safe_open(overlay, framework="pt", device="cpu") as f_ov:
        ov_keys = list(f_ov.keys())
        if not ov_keys:
            raise ValueError(f"Overlay contains no tensors: {overlay}")
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in ov_keys:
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
    for entry in sorted(os.listdir(src)):
        src_p = os.path.join(src, entry)
        dst_p = os.path.join(dst, entry)
        if os.path.isdir(src_p):
            if not dry_run:
                shutil.copytree(src_p, dst_p, copy_function=link_or_copy)
            continue

        if entry in by_shard:
            shard_tensors = {}
            with safe_open(src_p, framework="pt", device="cpu") as f_sh:
                shard_meta = f_sh.metadata() or {}
                for k in f_sh.keys():
                    if k in ov_tensors:
                        orig = f_sh.get_tensor(k)
                        rep = ov_tensors[k]
                        if orig.shape != rep.shape or orig.dtype != rep.dtype:
                            raise ValueError(
                                f"Shape/dtype mismatch on {k}: {rep.shape}/{rep.dtype} vs {orig.shape}/{orig.dtype}"
                            )
                        if k.endswith(".mul1") and orig.numel() == 1 and orig.item() != rep.item():
                            raise ValueError(
                                f"Codebook .mul1 mismatch on {k}: overlay={rep.item()} vs stock={orig.item()}"
                            )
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

    layers = sorted({int(k.split(".")[1]) for k in ov_keys if k.startswith("layers.")})
    meta = {
        "base": os.path.abspath(src),
        "overlay": os.path.basename(overlay),
        "n_edited": len(ov_keys),
        "layers": layers,
        "rewritten_shards": rewritten,
    }
    if not dry_run:
        with open(os.path.join(dst, "ABLIT_META.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"Grafted {len(ov_keys)} tensors into {dst} (rewrote {rewritten} shards)")
    else:
        print(
            f"Dry-run OK: {len(ov_keys)} tensors across {rewritten} shards verified against {src}"
        )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Stock EXL3 checkpoint directory")
    ap.add_argument("--overlay", required=True, help="EXL3 wo_b overlay safetensors file")
    ap.add_argument(
        "--dst",
        required=True,
        help="Output grafted checkpoint directory (must not exist or use --force)",
    )
    ap.add_argument("--force", action="store_true", help="Remove existing --dst before grafting")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate overlay keys, shapes, dtypes, and .mul1 parity without writing",
    )
    ap.add_argument(
        "--verify-sha256",
        default=None,
        help="Optional expected SHA-256 hex digest of --overlay",
    )
    args = ap.parse_args()
    graft(
        args.src,
        args.overlay,
        args.dst,
        force=args.force,
        dry_run=args.dry_run,
        expected_sha256=args.verify_sha256,
    )


if __name__ == "__main__":
    main()
