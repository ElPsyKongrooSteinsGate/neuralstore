from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.semantic_index import SemanticIndex


class SemanticIndexTests(unittest.TestCase):
    def test_insert_and_search_match_relevant_record(self):
        index = SemanticIndex(seed=7)
        index.insert_many([
            ("ada", {"name": "Ada", "role": "engineer", "focus": "distributed systems"}),
            ("linus", {"name": "Linus", "role": "maintainer", "focus": "operating systems"}),
            ("tariq", {"name": "Tariq", "role": "scientist", "focus": "machine learning"}),
        ])

        matches = index.search("software engineer building distributed systems", top_k=2)
        self.assertEqual(matches[0]["id"], "ada")
        self.assertIn("ada", [m["id"] for m in matches])

    def test_checkpoint_round_trip_preserves_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "semantic.pt"
            index = SemanticIndex(seed=7)
            index.insert("user-1", {"title": "data engineering", "summary": "build pipelines"})
            index.save(str(path))

            restored = SemanticIndex.load(str(path))
            self.assertEqual(restored.records, index.records)
            self.assertEqual(restored.search("pipeline engineering", top_k=1)[0]["id"], "user-1")


if __name__ == "__main__":
    unittest.main()
