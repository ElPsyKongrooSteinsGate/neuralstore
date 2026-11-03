from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.classifier import TextClassifier, load_labeled_dataset


class TextClassifierTests(unittest.TestCase):
    def test_sample_dataset_trains_and_predicts_expected_labels(self) -> None:
        dataset = Path(__file__).parent.parent / "data" / "samples" / "classifier_training.json"
        texts, labels = load_labeled_dataset(dataset)
        classifier = TextClassifier().fit(texts, labels)

        self.assertEqual(set(classifier.classes_), {"engineer", "maintainer", "scientist"})
        self.assertEqual(
            classifier.predict("I build cloud infrastructure and backend APIs.")["label"],
            "engineer",
        )
        self.assertEqual(
            classifier.predict("I review pull requests and coordinate project releases.")["label"],
            "maintainer",
        )
        prediction = classifier.predict("I research neural networks and language models.")
        self.assertEqual(prediction["label"], "scientist")
        self.assertGreaterEqual(prediction["confidence"], 0.0)
        self.assertLessEqual(prediction["confidence"], 1.0)

    def test_checkpoint_round_trip(self) -> None:
        classifier = TextClassifier().fit(
            ["build backend APIs", "develop cloud software", "review pull requests", "manage project releases"],
            ["engineer", "engineer", "maintainer", "maintainer"],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "classifier.joblib"
            classifier.save(path)
            restored = TextClassifier.load(path)
            self.assertEqual(restored.predict("build software APIs")["label"], "engineer")

    def test_dataset_loader_rejects_invalid_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps([{"text": "hello", "label": "only-one-class"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_labeled_dataset(path)

    def test_predict_requires_training(self) -> None:
        with self.assertRaises(RuntimeError):
            TextClassifier().predict("some text")


if __name__ == "__main__":
    unittest.main()
