#!/usr/bin/env python3
"""Unit tests for abliteration/graft_exl3_wo_b.py on synthetic EXL3 safetensors shards."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "abliteration"))
import graft_exl3_wo_b as grafter  # noqa: E402


class GraftExl3Test(unittest.TestCase):
    def _make_synthetic_checkpoint(self, root: Path) -> tuple[Path, Path]:
        stock = root / "stock"
        stock.mkdir()
        (stock / "sub").mkdir()
        (stock / "sub" / "tokenizer.txt").write_text("ok\n", encoding="utf-8")
        (stock / "config.json").write_text('{"model_type": "deepseek_v41"}\n', encoding="utf-8")

        shard1 = stock / "model-00001-of-00002.safetensors"
        shard2 = stock / "model-00002-of-00002.safetensors"

        save_file(
            {
                "layers.10.attn.wo_b.trellis": torch.ones((4, 4), dtype=torch.int16),
                "layers.10.attn.wo_b.suh": torch.ones((4,), dtype=torch.float16),
                "layers.10.attn.wo_b.svh": torch.ones((4,), dtype=torch.float16),
                "layers.10.attn.wo_b.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
                "layers.10.attn.other": torch.full((2, 2), 7.0, dtype=torch.float16),
            },
            str(shard1),
            metadata={"format": "pt"},
        )
        save_file(
            {
                "layers.0.mlp.weight": torch.full((2, 2), 3.0, dtype=torch.float16),
            },
            str(shard2),
            metadata={"format": "pt"},
        )

        index = {
            "weight_map": {
                "layers.10.attn.wo_b.trellis": shard1.name,
                "layers.10.attn.wo_b.suh": shard1.name,
                "layers.10.attn.wo_b.svh": shard1.name,
                "layers.10.attn.wo_b.mul1": shard1.name,
                "layers.10.attn.other": shard1.name,
                "layers.0.mlp.weight": shard2.name,
            }
        }
        (stock / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

        overlay = root / "overlay.safetensors"
        save_file(
            {
                "layers.10.attn.wo_b.trellis": torch.full((4, 4), 9, dtype=torch.int16),
                "layers.10.attn.wo_b.suh": torch.full((4,), 2.0, dtype=torch.float16),
                "layers.10.attn.wo_b.svh": torch.full((4,), 3.0, dtype=torch.float16),
                "layers.10.attn.wo_b.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
            },
            str(overlay),
        )
        return stock, overlay

    def test_graft_rewrites_edited_shard_and_hardlinks_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock, overlay = self._make_synthetic_checkpoint(root)
            dst = root / "grafted"

            sha = grafter.sha256_file(str(overlay))
            meta = grafter.graft(str(stock), str(overlay), str(dst), expected_sha256=sha)

            self.assertEqual(meta["n_edited"], 4)
            self.assertEqual(meta["layers"], [10])
            self.assertEqual(meta["rewritten_shards"], 1)
            self.assertTrue((dst / "ABLIT_META.json").is_file())
            self.assertTrue((dst / "sub" / "tokenizer.txt").is_file())

            # Untouched shard is hardlinked (same inode); rewritten shard is a distinct file
            s1_src = os.stat(stock / "model-00001-of-00002.safetensors")
            s1_dst = os.stat(dst / "model-00001-of-00002.safetensors")
            s2_src = os.stat(stock / "model-00002-of-00002.safetensors")
            s2_dst = os.stat(dst / "model-00002-of-00002.safetensors")
            self.assertNotEqual(s1_src.st_ino, s1_dst.st_ino)
            self.assertEqual(s2_src.st_ino, s2_dst.st_ino)

            with safe_open(str(dst / "model-00001-of-00002.safetensors"), framework="pt") as f:
                self.assertTrue(torch.equal(f.get_tensor("layers.10.attn.wo_b.trellis"), torch.full((4, 4), 9, dtype=torch.int16)))
                self.assertTrue(torch.equal(f.get_tensor("layers.10.attn.other"), torch.full((2, 2), 7.0, dtype=torch.float16)))
                self.assertEqual(f.get_tensor("layers.10.attn.wo_b.mul1").item(), 0x83DCD12D)

            # Stock shard remains completely untouched
            with safe_open(str(stock / "model-00001-of-00002.safetensors"), framework="pt") as f:
                self.assertTrue(torch.equal(f.get_tensor("layers.10.attn.wo_b.trellis"), torch.ones((4, 4), dtype=torch.int16)))

    def test_dry_run_creates_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock, overlay = self._make_synthetic_checkpoint(root)
            dst = root / "dry-dst"

            meta = grafter.graft(str(stock), str(overlay), str(dst), dry_run=True)
            self.assertEqual(meta["n_edited"], 4)
            self.assertFalse(dst.exists())

    def test_rejects_codebook_mul1_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock, _ = self._make_synthetic_checkpoint(root)
            bad = root / "bad_mul1.safetensors"
            save_file(
                {"layers.10.attn.wo_b.mul1": torch.tensor(0x11111111, dtype=torch.int64)},
                str(bad),
            )
            with self.assertRaisesRegex(ValueError, "Codebook .mul1 mismatch"):
                grafter.graft(str(stock), str(bad), str(root / "out"), dry_run=True)

    def test_rejects_shape_and_sha256_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stock, overlay = self._make_synthetic_checkpoint(root)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                grafter.graft(str(stock), str(overlay), str(root / "out"), expected_sha256="0" * 64)

            bad_shape = root / "bad_shape.safetensors"
            save_file(
                {"layers.10.attn.wo_b.trellis": torch.ones((2, 2), dtype=torch.int16)},
                str(bad_shape),
            )
            with self.assertRaisesRegex(ValueError, "Shape/dtype mismatch"):
                grafter.graft(str(stock), str(bad_shape), str(root / "out"), dry_run=True)


if __name__ == "__main__":
    unittest.main()
