#!/usr/bin/env python3
"""EVA regression tests for MiniRAG top_k and empty query handling."""

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag_engine import MiniRAGEngine


class TestEVATopKRegression(unittest.TestCase):
    def test_top_k_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eng = MiniRAGEngine(db_path=root / "idx.db", docs_dir=root / "docs")
            eng.index_document("doc1.md", "common word alpha beta")
            eng.index_document("doc2.md", "common word gamma delta")

            self.assertEqual(eng.retrieve("common", top_k=-1), [])
            self.assertEqual(eng.retrieve("common", top_k=0), [])
            self.assertEqual(eng.retrieve("   ", top_k=2), [])
            res = eng.retrieve("common", top_k=2)
            self.assertEqual(len(res), 2)


if __name__ == "__main__":
    unittest.main()
