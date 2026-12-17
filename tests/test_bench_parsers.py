import subprocess
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import perf_intel_bench as pib  # noqa: E402


class TestBenchParsersAndCleanup(unittest.TestCase):
    def test_extract_boxed_nested_braces_and_last_box(self):
        self.assertEqual(pib.extract_boxed(r"Step 1: \boxed{wrong} Final: \boxed{\frac{1}{9}}."), r"\frac{1}{9}")
        self.assertEqual(pib.extract_boxed(r"Therefore \boxed{638}"), "638")
        self.assertEqual(pib.extract_boxed("plain answer 42"), "plain answer 42")

    def test_norm_math_fractions_and_spaces(self):
        self.assertEqual(pib.norm_math(r"\frac{1}{9}"), "1/9")
        self.assertEqual(pib.norm_math(r" \dfrac{12}{35} "), "12/35")
        self.assertEqual(pib.norm_math(" 638 "), "638")

    def test_dup8_repetition_detector(self):
        unique_text = " ".join(f"word_{i}" for i in range(40))
        self.assertEqual(pib.dup8(unique_text), 0.0)
        repeated = ("alpha beta gamma delta epsilon zeta eta theta " * 6).strip()
        self.assertGreater(pib.dup8(repeated), 0.7)
        self.assertEqual(pib.dup8("short text only"), 0.0)

    def test_cleanup_caches_dry_run_and_apply_preserve_newest(self):
        script = ROOT / "scripts" / "cleanup_caches.sh"
        with tempfile.TemporaryDirectory() as td:
            cache_root = Path(td) / "dsv41-tensorfold"
            pdir = cache_root / "prepared-model"
            old_hash = pdir / ("a" * 64)
            new_hash = pdir / ("b" * 64)
            legacy = cache_root / "engram-1bae0e10"
            for d in (old_hash, new_hash, legacy):
                d.mkdir(parents=True)
                (d / "dummy.bin").write_bytes(b"x" * 16)
            # Ensure new_hash has strictly newer mtime than old_hash
            import os, time
            now = time.time()
            os.utime(old_hash, (now - 100, now - 100))
            os.utime(new_hash, (now, now))

            # Dry-run must not delete anything
            r_dry = subprocess.run(
                ["bash", str(script), "--cache-root", str(cache_root), "--container", "nonexistent-test-ctr"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[DRY-RUN]", r_dry.stdout)
            self.assertTrue(old_hash.exists())
            self.assertTrue(new_hash.exists())
            self.assertTrue(legacy.exists())

            # Apply must delete old_hash & legacy while preserving newest prepared hash
            subprocess.run(
                ["bash", str(script), "--cache-root", str(cache_root), "--container", "nonexistent-test-ctr", "--apply"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertFalse(old_hash.exists())
            self.assertFalse(legacy.exists())
            self.assertTrue(new_hash.exists())


if __name__ == "__main__":
    unittest.main()
