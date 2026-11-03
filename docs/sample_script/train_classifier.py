"""Train the supervised text classifier from the bundled labeled examples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import TextClassifier, load_labeled_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression and classify sample text."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "samples" / "classifier_training.json",
        help="JSON training dataset with text and label fields.",
    )
    parser.add_argument(
        "--text",
        action="append",
        help="Text to classify; may be supplied more than once.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="Optional path to save the trained classifier checkpoint.",
    )
    args = parser.parse_args()

    texts, labels = load_labeled_dataset(args.dataset)
    classifier = TextClassifier().fit(texts, labels)
    print(f"Trained on {len(texts)} examples across {len(classifier.classes_)} labels.")
    print("Labels:", ", ".join(classifier.classes_))

    if args.save:
        classifier.save(args.save)
        print(f"Saved classifier to {args.save}")

    prediction_texts = args.text or [
        "I build cloud services and distributed database infrastructure.",
        "I review pull requests and coordinate open source releases.",
        "I research neural networks and evaluate language models.",
    ]
    for text in prediction_texts:
        result = classifier.predict(text)
        print(f"\nText: {text}")
        print(f"Predicted label: {result['label']} (model probability: {result['confidence']:.3f})")

    print("\nThis bundled dataset is synthetic demonstration data, not a benchmark.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
