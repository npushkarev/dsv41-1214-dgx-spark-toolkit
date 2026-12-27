#!/usr/bin/env python3
"""Unit tests for high-iq/graft_high_iq_overlay.py (variable-K EXL3 upgrades + ablit protection)."""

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
sys.path.insert(0, str(REPO_ROOT / "high-iq"))
import graft_high_iq_overlay as hiq  # noqa: E402


class GraftHighIqTest(unittest.TestCase):
    def _make_checkpoint(self, root: Path) -> tuple[Path, Path]:
        base = root / "ablit"
        base.mkdir()
        (base / "config.json").write_text('{"model_type": "deepseek_v41"}\n', encoding="utf-8")
        (base / "ABLIT_META.json").write_text('{"lambda_attn": 3.5}\n', encoding="utf-8")

        s1 = base / "model-00001-of-00003.safetensors"
        s2 = base / "model-00002-of-00003.safetensors"
        s3 = base / "model-00003-of-00003.safetensors"

        # Shard 1: head (K=6) + mtp.0.main_proj (K=4)
        save_file(
            {
                "head.trellis": torch.ones((2, 4, 6 * 16), dtype=torch.int16),
                "head.suh": torch.ones((32,), dtype=torch.float16),
                "head.svh": torch.ones((64,), dtype=torch.float16),
                "head.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
                "mtp.0.main_proj.trellis": torch.ones((2, 2, 4 * 16), dtype=torch.int16),
                "mtp.0.main_proj.suh": torch.ones((32,), dtype=torch.float16),
                "mtp.0.main_proj.svh": torch.ones((32,), dtype=torch.float16),
                "mtp.0.main_proj.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
            },
            str(s1),
        )
        # Shard 2: L10 shared_experts (K=5) + protected L10 attn.wo_b (K=5)
        save_file(
            {
                "layers.10.ffn.shared_experts.w1.trellis": torch.ones((2, 2, 5 * 16), dtype=torch.int16),
                "layers.10.ffn.shared_experts.w1.suh": torch.ones((32,), dtype=torch.float16),
                "layers.10.ffn.shared_experts.w1.svh": torch.ones((32,), dtype=torch.float16),
                "layers.10.ffn.shared_experts.w1.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
                "layers.10.attn.wo_b.trellis": torch.full((2, 2, 5 * 16), 77, dtype=torch.int16),
                "layers.10.attn.wo_b.suh": torch.ones((32,), dtype=torch.float16),
                "layers.10.attn.wo_b.svh": torch.ones((32,), dtype=torch.float16),
                "layers.10.attn.wo_b.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
            },
            str(s2),
        )
        # Shard 3: untouched routed expert shard
        save_file(
            {"layers.10.ffn.experts.0.w1.trellis": torch.full((2, 2, 3 * 16), 5, dtype=torch.int16)},
            str(s3),
        )

        index = {
            "metadata": {"total_size": 100000},
            "weight_map": {
                "head.trellis": s1.name,
                "head.suh": s1.name,
                "head.svh": s1.name,
                "head.mul1": s1.name,
                "mtp.0.main_proj.trellis": s1.name,
                "mtp.0.main_proj.suh": s1.name,
                "mtp.0.main_proj.svh": s1.name,
                "mtp.0.main_proj.mul1": s1.name,
                "layers.10.ffn.shared_experts.w1.trellis": s2.name,
                "layers.10.ffn.shared_experts.w1.suh": s2.name,
                "layers.10.ffn.shared_experts.w1.svh": s2.name,
                "layers.10.ffn.shared_experts.w1.mul1": s2.name,
                "layers.10.attn.wo_b.trellis": s2.name,
                "layers.10.attn.wo_b.suh": s2.name,
                "layers.10.attn.wo_b.svh": s2.name,
                "layers.10.attn.wo_b.mul1": s2.name,
                "layers.10.ffn.experts.0.w1.trellis": s3.name,
            },
        }
        (base / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

        overlay = root / "high_iq_overlay.safetensors"
        save_file(
            {
                "head.trellis": torch.full((2, 4, 8 * 16), 9, dtype=torch.int16),
                "head.suh": torch.full((32,), 2.0, dtype=torch.float16),
                "head.svh": torch.full((64,), 3.0, dtype=torch.float16),
                "head.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
                "mtp.0.main_proj.trellis": torch.full((2, 2, 6 * 16), 8, dtype=torch.int16),
                "mtp.0.main_proj.suh": torch.full((32,), 2.0, dtype=torch.float16),
                "mtp.0.main_proj.svh": torch.full((32,), 3.0, dtype=torch.float16),
                "mtp.0.main_proj.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
                "layers.10.ffn.shared_experts.w1.trellis": torch.full((2, 2, 6 * 16), 6, dtype=torch.int16),
                "layers.10.ffn.shared_experts.w1.suh": torch.full((32,), 2.0, dtype=torch.float16),
                "layers.10.ffn.shared_experts.w1.svh": torch.full((32,), 3.0, dtype=torch.float16),
                "layers.10.ffn.shared_experts.w1.mul1": torch.tensor(0x83DCD12D, dtype=torch.int64),
            },
            str(overlay),
        )
        return base, overlay

    def test_graft_upgrades_k_preserves_ablit_and_hardlinks_experts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, overlay = self._make_checkpoint(root)
            dst = root / "ablit-high-iq"

            meta = hiq.graft(str(base), str(overlay), str(dst), expected_sha256=hiq.sha256_file(str(overlay)))
            self.assertEqual(meta["n_edited_matrices"], 3)
            self.assertEqual(meta["bpw_upgrades"], {"K4->K6": 1, "K5->K6": 1, "K6->K8": 1})
            self.assertEqual(meta["rewritten_shards"], 2)
            self.assertTrue(meta["ablit_l10_35_wo_b_untouched"])
            self.assertTrue((dst / "ABLIT_META.json").is_file())
            self.assertTrue((dst / "HIGH_IQ_META.json").is_file())

            # Shard 3 (routed experts) must be hardlinked (same inode)
            self.assertEqual(
                os.stat(base / "model-00003-of-00003.safetensors").st_ino,
                os.stat(dst / "model-00003-of-00003.safetensors").st_ino,
            )
            # Head upgraded to K=8, protected L10 wo_b untouched at value 77
            with safe_open(str(dst / "model-00001-of-00003.safetensors"), framework="pt") as f:
                self.assertEqual(list(f.get_tensor("head.trellis").shape), [2, 4, 8 * 16])
                self.assertEqual(list(f.get_tensor("mtp.0.main_proj.trellis").shape), [2, 2, 6 * 16])
            with safe_open(str(dst / "model-00002-of-00003.safetensors"), framework="pt") as f:
                self.assertEqual(list(f.get_tensor("layers.10.ffn.shared_experts.w1.trellis").shape), [2, 2, 6 * 16])
                self.assertTrue(
                    torch.equal(f.get_tensor("layers.10.attn.wo_b.trellis"), torch.full((2, 2, 5 * 16), 77, dtype=torch.int16))
                )
            # Updated index total_size increased by exact delta_bytes
            new_idx = json.loads((dst / "model.safetensors.index.json").read_text())
            self.assertEqual(new_idx["metadata"]["total_size"], 100000 + meta["delta_bytes"])
            self.assertGreater(meta["delta_bytes"], 0)

    def test_selective_groups_only_rewrites_selected_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, overlay = self._make_checkpoint(root)
            dst = root / "head-mtp-only"
            meta = hiq.graft(str(base), str(overlay), str(dst), groups=["head", "mtp"])
            self.assertEqual(meta["groups"], ["head", "mtp"])
            self.assertEqual(meta["rewritten_shards"], 1)
            # Shard 2 must be hardlinked untouched when only head,mtp requested
            self.assertEqual(
                os.stat(base / "model-00002-of-00003.safetensors").st_ino,
                os.stat(dst / "model-00002-of-00003.safetensors").st_ino,
            )

    def test_refuses_to_overwrite_protected_ablit_l10_35_wob(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, _ = self._make_checkpoint(root)
            bad = root / "bad_ablit.safetensors"
            save_file(
                {"layers.10.attn.wo_b.trellis": torch.ones((2, 2, 6 * 16), dtype=torch.int16)},
                str(bad),
            )
            with self.assertRaisesRegex(ValueError, "protected abliterated tensor"):
                hiq.graft(str(base), str(bad), str(root / "out"), dry_run=True)

    def test_refuses_invalid_trellis_width_and_tile_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base, _ = self._make_checkpoint(root)
            bad_k = root / "bad_k.safetensors"
            save_file({"head.trellis": torch.ones((2, 4, 9 * 16), dtype=torch.int16)}, str(bad_k))
            with self.assertRaisesRegex(ValueError, "Invalid EXL3 trellis width"):
                hiq.graft(str(base), str(bad_k), str(root / "out"), dry_run=True)

            bad_tile = root / "bad_tile.safetensors"
            save_file({"head.trellis": torch.ones((4, 4, 8 * 16), dtype=torch.int16)}, str(bad_tile))
            with self.assertRaisesRegex(ValueError, "Trellis tile shape mismatch"):
                hiq.graft(str(base), str(bad_tile), str(root / "out"), dry_run=True)


if __name__ == "__main__":
    unittest.main()
