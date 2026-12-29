#!/usr/bin/env python3
"""Pure-stdlib unit tests for high-iq/graft_max_iq.py and high-iq/quantize_max_iq.py.

Requires ZERO third-party packages (no torch, no safetensors): constructs synthetic
safetensors binary headers directly with ``struct`` + ``json`` and validates:
  - Half-bit EXL3 trellis width checks (``shape[2] % 8 == 0``; ``k2`` in 5/6/7/12
    accepted; non-multiples of 8 and out-of-range ``k2`` rejected).
  - Strict ``drowzeys lambda=3.5`` ``L10..35 attn.wo_b`` protection (blocked without
    ``--allow-drowzeys-wob``, blocked on missing/non-drowzeys metadata even with the
    flag, allowed only with both verified drowzeys metadata and the flag).
  - ``py_compile`` syntax validation of both ``quantize_max_iq.py`` and
    ``graft_max_iq.py``.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import py_compile
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HIGH_IQ_DIR = REPO_ROOT / "high-iq"
if str(HIGH_IQ_DIR) not in sys.path:
    sys.path.insert(0, str(HIGH_IQ_DIR))

import graft_max_iq as gmi  # noqa: E402
import quantize_max_iq as qmi  # noqa: E402

DTYPE_SIZES = {
    "I16": 2,
    "F16": 2,
    "I64": 8,
    "F32": 4,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
}


def write_synthetic_safetensors(
    path: Path,
    specs: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a minimal valid safetensors binary header (no payload needed for dry-run)."""
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, (dtype, shape) in specs.items():
        nbytes = math.prod(shape) * DTYPE_SIZES[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)


def matrix_specs(base: str, in_tiles: int, out_tiles: int, trellis_w: int) -> dict[str, tuple[str, list[int]]]:
    return {
        f"{base}.trellis": ("I16", [in_tiles, out_tiles, trellis_w]),
        f"{base}.suh": ("F16", [in_tiles * 16]),
        f"{base}.svh": ("F16", [out_tiles * 16]),
        f"{base}.mul1": ("I64", []),
    }


def make_base_checkpoint(root: Path) -> Path:
    base = root / "base-ablit-high-iq"
    base.mkdir()

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"

    s1_specs: dict[str, tuple[str, list[int]]] = {}
    # L9 & L36 are outside L10..35 ablit window; L10 & L35 are inside protected window (k2=10 => 5.0 bpw)
    for layer in (9, 10, 35, 36):
        s1_specs.update(matrix_specs(f"layers.{layer}.attn.wo_b", 2, 2, 10 * 8))

    s2_specs: dict[str, tuple[str, list[int]]] = {}
    # Routed experts at half-bit 2.5 bpw (k2=5 => width 40) and 3.0 bpw (k2=6 => width 48)
    s2_specs.update(matrix_specs("layers.18.ffn.experts.0.w1", 2, 4, 5 * 8))
    s2_specs.update(matrix_specs("layers.24.ffn.experts.0.w1", 2, 4, 5 * 8))
    s2_specs.update(matrix_specs("layers.24.ffn.experts.1.w1", 2, 4, 5 * 8))
    s2_specs.update(matrix_specs("layers.26.ffn.experts.0.w1", 2, 4, 6 * 8))

    write_synthetic_safetensors(base / shard1_name, s1_specs)
    write_synthetic_safetensors(base / shard2_name, s2_specs)

    weight_map = {k: shard1_name for k in s1_specs}
    weight_map.update({k: shard2_name for k in s2_specs})
    index = {"metadata": {"total_size": 1000000}, "weight_map": weight_map}
    with open(base / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump(index, f)
    return base


class TestMaxIqScripts(unittest.TestCase):
    def _run_dry_graft(self, base: Path, overlays: list[Path], root: Path, **kwargs) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            return gmi.graft(
                str(base),
                [str(p) for p in overlays],
                str(root / "out"),
                dry_run=True,
                **kwargs,
            )

    def test_py_compile_max_iq_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            for script_name in ("quantize_max_iq.py", "graft_max_iq.py"):
                src = HIGH_IQ_DIR / script_name
                self.assertTrue(src.is_file(), f"Missing script: {src}")
                cfile = out_dir / f"{src.stem}.pyc"
                py_compile.compile(str(src), cfile=str(cfile), doraise=True)
                self.assertTrue(cfile.is_file())
                self.assertGreater(cfile.stat().st_size, 0)

    def test_half_bit_trellis_widths_accepted(self) -> None:
        """k2=5 (2.5bpw), k2=6 (3.0bpw), k2=7 (3.5bpw), and k2=12 (6.0bpw) are accepted."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = make_base_checkpoint(root)
            ov = root / "half_bit_valid.safetensors"
            specs: dict[str, tuple[str, list[int]]] = {}
            specs.update(matrix_specs("layers.24.ffn.experts.1.w1", 2, 4, 5 * 8))   # k2=5 (2.5 -> 2.5 bpw)
            specs.update(matrix_specs("layers.18.ffn.experts.0.w1", 2, 4, 6 * 8))   # k2=6 (2.5 -> 3.0 bpw)
            specs.update(matrix_specs("layers.24.ffn.experts.0.w1", 2, 4, 7 * 8))   # k2=7 (2.5 -> 3.5 bpw)
            specs.update(matrix_specs("layers.26.ffn.experts.0.w1", 2, 4, 7 * 8))   # k2=7 (3.0 -> 3.5 bpw)
            specs.update(matrix_specs("layers.9.attn.wo_b", 2, 2, 12 * 8))          # k2=12 (5.0 -> 6.0 bpw, L9 unprotected)
            write_synthetic_safetensors(ov, specs)

            meta = self._run_dry_graft(base, [ov], root)
            self.assertEqual(meta["n_edited_matrices"], 5)
            self.assertEqual(meta["n_edited_tensors"], 20)
            self.assertEqual(meta["rewritten_shards"], 2)
            self.assertFalse(meta["drowzeys_wob_upgraded"])
            self.assertEqual(
                meta["bpw_upgrades"],
                {
                    "2.5b->2.5b": 1,
                    "2.5b->3b": 1,
                    "2.5b->3.5b": 1,
                    "3b->3.5b": 1,
                    "5b->6b": 1,
                },
            )
            expected_delta = (
                2 * 4 * (40 - 40) * 2
                + 2 * 4 * (48 - 40) * 2
                + 2 * 4 * (56 - 40) * 2
                + 2 * 4 * (56 - 48) * 2
                + 2 * 2 * (96 - 80) * 2
            )
            self.assertEqual(meta["delta_bytes"], expected_delta)

    def test_non_multiple_of_8_and_invalid_k2_trellis_rejected(self) -> None:
        """Non-multiple-of-8 trellis widths and unsupported k2 values must raise ValueError."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = make_base_checkpoint(root)

            # Non-multiples of 8
            for bad_width in (39, 41, 44, 50, 52, 90):
                ov = root / f"bad_mod8_{bad_width}.safetensors"
                write_synthetic_safetensors(
                    ov,
                    {"layers.18.ffn.experts.0.w1.trellis": ("I16", [2, 4, bad_width])},
                )
                with self.assertRaisesRegex(ValueError, "Invalid EXL3 half-bit trellis width"):
                    self._run_dry_graft(base, [ov], root)

            # Multiples of 8 whose k2 is outside VALID_K2 (2, 15, 18)
            for bad_k2 in (2, 15, 18):
                ov = root / f"bad_k2_{bad_k2}.safetensors"
                write_synthetic_safetensors(
                    ov,
                    {"layers.18.ffn.experts.0.w1.trellis": ("I16", [2, 4, bad_k2 * 8])},
                )
                with self.assertRaisesRegex(ValueError, "Invalid EXL3 half-bit trellis width"):
                    self._run_dry_graft(base, [ov], root)

            # Tile shape mismatch
            ov_tile = root / "bad_tile.safetensors"
            write_synthetic_safetensors(
                ov_tile,
                {"layers.18.ffn.experts.0.w1.trellis": ("I16", [4, 4, 6 * 8])},
            )
            with self.assertRaisesRegex(ValueError, "Trellis tile shape mismatch"):
                self._run_dry_graft(base, [ov_tile], root)

            # Dtype mismatch
            ov_dt = root / "bad_dtype.safetensors"
            write_synthetic_safetensors(
                ov_dt,
                {"layers.18.ffn.experts.0.w1.trellis": ("F16", [2, 4, 6 * 8])},
            )
            with self.assertRaisesRegex(ValueError, "Dtype mismatch"):
                self._run_dry_graft(base, [ov_dt], root)

    def test_drowzeys_wob_blocked_without_flag(self) -> None:
        """L10..35 attn.wo_b is blocked by default even with valid drowzeys metadata."""
        self.assertFalse(gmi.is_ablit_wob("layers.9.attn.wo_b.trellis"))
        self.assertTrue(gmi.is_ablit_wob("layers.10.attn.wo_b.trellis"))
        self.assertTrue(gmi.is_ablit_wob("layers.24.attn.wo_b.suh"))
        self.assertTrue(gmi.is_ablit_wob("layers.35.attn.wo_b.mul1"))
        self.assertFalse(gmi.is_ablit_wob("layers.36.attn.wo_b.trellis"))
        self.assertFalse(gmi.is_ablit_wob("layers.10.attn.wo_a.trellis"))

        valid_meta = {
            "ablit_source": gmi.DROWZEYS_SOURCE_ID,
            "ablit_lambda": "3.5",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = make_base_checkpoint(root)
            for layer in (10, 35):
                ov = root / f"wob_L{layer}.safetensors"
                write_synthetic_safetensors(
                    ov,
                    matrix_specs(f"layers.{layer}.attn.wo_b", 2, 2, 12 * 8),
                    metadata=valid_meta,
                )
                with self.assertRaisesRegex(ValueError, "Refused to overwrite protected abliterated tensor"):
                    self._run_dry_graft(base, [ov], root, allow_drowzeys_wob=False)

    def test_drowzeys_wob_blocked_on_non_drowzeys_metadata_even_with_flag(self) -> None:
        """Even with --allow-drowzeys-wob, missing or non-drowzeys lambda=3.5 metadata is rejected."""
        bad_metadatas = [
            None,
            {},
            {"ablit_source": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "ablit_lambda": "3.5"},
            {"ablit_source": gmi.DROWZEYS_SOURCE_ID, "ablit_lambda": "3.0"},
            {"ablit_source": gmi.DROWZEYS_SOURCE_ID},
            {"ablit_lambda": "3.5"},
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = make_base_checkpoint(root)
            for idx, meta in enumerate(bad_metadatas):
                ov = root / f"bad_wob_meta_{idx}.safetensors"
                write_synthetic_safetensors(
                    ov,
                    matrix_specs("layers.10.attn.wo_b", 2, 2, 12 * 8),
                    metadata=meta,
                )
                with self.assertRaisesRegex(ValueError, "lacks verified drowzeys lambda=3.5 metadata"):
                    self._run_dry_graft(base, [ov], root, allow_drowzeys_wob=True)

    def test_drowzeys_wob_allowed_with_valid_metadata_and_flag(self) -> None:
        """Valid drowzeys lambda=3.5 metadata + --allow-drowzeys-wob allows L10..35 wo_b K6 upgrade."""
        valid_meta = {
            "ablit_source": gmi.DROWZEYS_SOURCE_ID,
            "ablit_lambda": "3.5",
            "group": "wob_ablit_k6",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = make_base_checkpoint(root)
            ov = root / "wob_drowzeys_k6.safetensors"
            specs = {}
            specs.update(matrix_specs("layers.10.attn.wo_b", 2, 2, 12 * 8))
            specs.update(matrix_specs("layers.35.attn.wo_b", 2, 2, 12 * 8))
            write_synthetic_safetensors(ov, specs, metadata=valid_meta)

            meta = self._run_dry_graft(base, [ov], root, allow_drowzeys_wob=True)
            self.assertTrue(meta["drowzeys_wob_upgraded"])
            self.assertEqual(meta["n_edited_matrices"], 2)
            self.assertEqual(meta["n_edited_tensors"], 8)
            self.assertEqual(meta["bpw_upgrades"], {"5b->6b": 2})
            self.assertEqual(meta["delta_bytes"], 2 * (2 * 2 * (96 - 80) * 2))

    def test_multi_overlay_precedence_and_quantize_target_plan(self) -> None:
        """Higher k2 wins when overlays overlap; quantize_max_iq resolves max bitrate per layer."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = make_base_checkpoint(root)
            ov_k6 = root / "exp_k3.safetensors"
            ov_k7 = root / "exp_k35.safetensors"
            write_synthetic_safetensors(ov_k6, matrix_specs("layers.24.ffn.experts.0.w1", 2, 4, 6 * 8))
            write_synthetic_safetensors(ov_k7, matrix_specs("layers.24.ffn.experts.0.w1", 2, 4, 7 * 8))

            for order in ([ov_k6, ov_k7], [ov_k7, ov_k6]):
                meta = self._run_dry_graft(base, order, root)
                self.assertEqual(meta["bpw_upgrades"], {"2.5b->3.5b": 1})

        self.assertEqual(qmi.parse_layer_filter("18-20, 24, 26-27"), {18, 19, 20, 24, 26, 27})
        wob_layers, exp_layers = qmi.build_target_plan(
            ["wob_ablit_k6", "experts_l18_25_k3", "experts_l24_31_k35"],
            None,
        )
        self.assertEqual(wob_layers, list(range(10, 36)))
        self.assertEqual(exp_layers[18], 3.0)
        self.assertEqual(exp_layers[23], 3.0)
        self.assertEqual(exp_layers[24], 3.5)
        self.assertEqual(exp_layers[25], 3.5)
        self.assertEqual(exp_layers[31], 3.5)


if __name__ == "__main__":
    unittest.main()
