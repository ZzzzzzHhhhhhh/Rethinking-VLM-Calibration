"""Verify that the shared Qwen2-VL/Qwen3-VL numerical kernel matches its locked SHA-256."""

import ast
import hashlib
from pathlib import Path
import unittest


class ScienceKernelHashTests(unittest.TestCase):
    def test_qwen_pruner_sha256_matches_locked_science(self):
        repo_root = Path(__file__).resolve().parents[1]
        kernel_path = repo_root / "vlm_calib" / "qwen2vl" / "activation_aware_pruner.py"
        science_path = repo_root / "vlm_calib" / "qwen3vl" / "science.py"

        tree = ast.parse(science_path.read_text(encoding="utf-8"))
        expected = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "SOURCE_SHA256":
                        expected = ast.literal_eval(node.value)
        self.assertIsNotNone(expected, "SOURCE_SHA256 not found in science.py")
        actual = hashlib.sha256(kernel_path.read_bytes()).hexdigest()
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
