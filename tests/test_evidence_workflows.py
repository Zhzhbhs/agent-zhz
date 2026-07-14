from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

import advanced_features
import agent_web


class EvidenceWorkflowTests(unittest.TestCase):
    def test_memory_merge_records_duplicate_supplement_and_conflict(self) -> None:
        merged, comparison = advanced_features.merge_memory_content(
            "# Demo\n模型：base\n能力：关键词\n",
            "# Demo\n模型：dpo\n能力：关键词\n补充：向量\n",
        )
        self.assertIn("模型：dpo", merged)
        self.assertNotIn("模型：base", merged)
        self.assertEqual(comparison["duplicate_lines_skipped"], ["# Demo", "能力：关键词"])
        self.assertEqual(comparison["supplement_lines_appended"], ["补充：向量"])
        self.assertEqual(comparison["conflicts_resolved"][0]["field"], "模型")

    def test_advanced_evidence_uses_canonical_module_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(evidence_root=str(root), run_id="unit", outdir=None)
            directories, index_dir = advanced_features._module_outdirs(args)
            self.assertEqual(index_dir, root)
            for module in ("B1", "B2", "B3", "B4", "B5"):
                self.assertEqual(directories[module], root / module / "unit" / "advanced")
                self.assertTrue(directories[module].is_dir())

    def test_web_default_output_is_under_b1(self) -> None:
        args = agent_web.build_parser().parse_args([])
        self.assertEqual(Path(args.outdir), PROJECT_ROOT / "outputs" / "B1" / "web_chat")


if __name__ == "__main__":
    unittest.main()
