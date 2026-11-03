"""Supervised TF-IDF and Logistic Regression text classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _to_text(value: Any) -> str:
    """Convert text or a JSON-like record into stable classifier input text."""
    if isinstance(value, str):
        return value.strip()
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("input must be a string or JSON-serializable value") from exc


def load_labeled_dataset(path: str | Path) -> tuple[list[str], list[str]]:
    """Load a JSON array containing non-empty ``text`` and ``label`` strings."""
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid classifier dataset JSON at line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(payload, list) or not payload:
        raise ValueError("Classifier dataset must be a non-empty JSON list.")

    texts: list[str] = []
    labels: list[str] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset entry {index} must be an object.")
        text = item.get("text")
        label = item.get("label")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Dataset entry {index} must have non-empty text.")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Dataset entry {index} must have a non-empty label.")
        texts.append(text.strip())
        labels.append(label.strip())

    if len(set(labels)) < 2:
        raise ValueError("Classifier training data must contain at least two labels.")
    return texts, labels


class TextClassifier:
    """A small supervised text classifier using TF-IDF and Logistic Regression.

    Call :meth:`fit` with labeled examples before calling :meth:`predict`.
    Dicts and other JSON values may be supplied for prediction; they are
    serialized to stable text before vectorization.
    """

    def __init__(self, *, random_state: int = 7, max_iter: int = 1000):
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )),
            ("classifier", LogisticRegression(
                max_iter=max_iter,
                random_state=random_state,
            )),
        ])
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def classes_(self) -> list[str]:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before accessing classifier classes.")
        return [str(label) for label in self.pipeline.named_steps["classifier"].classes_]

    def fit(self, texts: Iterable[Any], labels: Sequence[str]) -> "TextClassifier":
        prepared_texts = [_to_text(text) for text in texts]
        prepared_labels = list(labels)
        if not prepared_texts or len(prepared_texts) != len(prepared_labels):
            raise ValueError("texts and labels must have the same non-zero length")
        if any(not text for text in prepared_texts):
            raise ValueError("training texts must not be empty")
        if any(not isinstance(label, str) or not label.strip() for label in prepared_labels):
            raise ValueError("labels must be non-empty strings")
        if len(set(prepared_labels)) < 2:
            raise ValueError("training data must contain at least two labels")

        self.pipeline.fit(prepared_texts, prepared_labels)
        self._is_fitted = True
        return self

    def predict(self, text: Any) -> dict[str, Any]:
        """Return the predicted label, its model probability, and all probabilities."""
        if not self._is_fitted:
            raise RuntimeError("Call fit() before predict().")
        prepared_text = _to_text(text)
        if not prepared_text:
            raise ValueError("prediction text must not be empty")

        probabilities = self.pipeline.predict_proba([prepared_text])[0]
        best_index = int(probabilities.argmax())
        classes = self.pipeline.named_steps["classifier"].classes_
        return {
            "label": str(classes[best_index]),
            "confidence": float(probabilities[best_index]),
            "probabilities": {
                str(label): float(probability)
                for label, probability in zip(classes, probabilities)
            },
        }

    def save(self, path: str | Path) -> None:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before saving the classifier.")
        joblib.dump({"version": 1, "pipeline": self.pipeline}, path)

    @classmethod
    def load(cls, path: str | Path) -> "TextClassifier":
        """Load a classifier checkpoint. Only load checkpoint files you trust."""
        checkpoint = joblib.load(path)
        if not isinstance(checkpoint, dict) or checkpoint.get("version") != 1:
            raise ValueError("Unsupported classifier checkpoint version")
        classifier = cls()
        classifier.pipeline = checkpoint["pipeline"]
        classifier._is_fitted = True
        return classifier
