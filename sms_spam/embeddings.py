"""Frozen sentence-embedding feature extraction and linear classifier experiments."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

from sms_spam.data import PROJECT_ROOT, SPLITS_DIR, load_splits
from sms_spam.evaluation import evaluate_predictions
from sms_spam.preprocessing import PREPROCESSORS, transform_texts

MILESTONE3_RESULTS_DIR = PROJECT_ROOT / "reports" / "milestone3"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class SentenceEmbeddingEncoder(BaseEstimator, TransformerMixin):
    """Encode texts into frozen L2-normalized sentence embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def fit(self, X, y=None):
        self._get_model()
        return self

    def transform(self, X) -> np.ndarray:
        model = self._get_model()
        texts = list(X)
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)


@dataclass(frozen=True)
class EmbeddingExperimentResult:
    model_label: str
    embedding_model: str
    preprocessing_variants: List[str] | None
    C: float
    class_weight: str | None
    dataset_variant: str
    classifier: LogisticRegression
    predictions: pd.DataFrame
    metrics: dict[str, object]
    encode_train_seconds: float
    encode_val_seconds: float
    train_seconds: float
    inference_seconds: float
    run_id: str
    output_dir: Path | None

    def summary(self) -> dict[str, object]:
        scalar_metrics = {
            name: value for name, value in self.metrics.items() if isinstance(value, (int, float))
        }
        return {
            "dataset_variant": self.dataset_variant,
            "model": self.model_label,
            "embedding_model": self.embedding_model,
            "preprocessing": "+".join(self.preprocessing_variants or []) or "raw",
            "C": self.C,
            "class_weight": self.class_weight or "none",
            **scalar_metrics,
            "encode_train_seconds": self.encode_train_seconds,
            "encode_val_seconds": self.encode_val_seconds,
            "train_seconds": self.train_seconds,
            "inference_seconds": self.inference_seconds,
            "inference_ms_per_message": 1000 * (self.encode_val_seconds + self.inference_seconds) / len(self.predictions),
            "run_id": self.run_id,
        }


def encode_split_texts(
    encoder: SentenceEmbeddingEncoder,
    train_texts: pd.Series,
    val_texts: pd.Series,
    *,
    preprocessing_variants: List[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Encode train and validation texts once, returning embeddings and timings."""
    train_input = train_texts
    val_input = val_texts
    for preprocessing_variant in (preprocessing_variants or []):
        if preprocessing_variant is not None:
            if preprocessing_variant not in PREPROCESSORS:
                raise ValueError(f"Unknown preprocessing variant {preprocessing_variant!r}.")
            train_input = transform_texts(train_input, variant=preprocessing_variant)
            val_input = transform_texts(val_input, variant=preprocessing_variant)
        else:
            train_input = train_input.tolist()
            val_input = val_input.tolist()

    t0 = perf_counter()
    X_train = encoder.transform(train_input)
    encode_train_seconds = perf_counter() - t0

    t1 = perf_counter()
    X_val = encoder.transform(val_input)
    encode_val_seconds = perf_counter() - t1

    return X_train, X_val, encode_train_seconds, encode_val_seconds


def run_embedding_linear_experiment(
    model_label: str,
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    preprocessing_variants: List[str] | None = None,
    C: float = 1.0,
    class_weight: str | None = None,
    threshold: float = 0.5,
    dataset_variant: str = "no_duplicates",
    split_dir: str | Path = SPLITS_DIR,
    output_dir: str | Path | None = MILESTONE3_RESULTS_DIR,
    precomputed: tuple[np.ndarray, np.ndarray, float, float] | None = None,
) -> EmbeddingExperimentResult:
    """Train LogisticRegression on frozen sentence embeddings and evaluate on validation."""
    splits = load_splits(dataset_variant, split_dir=split_dir)
    train_df, val_df = splits.train, splits.validation

    if precomputed is None:
        encoder = SentenceEmbeddingEncoder(model_name=embedding_model)
        X_train, X_val, encode_train_seconds, encode_val_seconds = encode_split_texts(
            encoder,
            train_df["text"],
            val_df["text"],
            preprocessing_variants=preprocessing_variants,
        )
    else:
        X_train, X_val, encode_train_seconds, encode_val_seconds = precomputed

    classifier = LogisticRegression(
        C=C,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=2000,
        random_state=42,
    )

    t_train = perf_counter()
    classifier.fit(X_train, train_df["label"])
    train_seconds = perf_counter() - t_train

    t_inf = perf_counter()
    probabilities = classifier.predict_proba(X_val)
    spam_index = list(classifier.classes_).index("spam")
    spam_scores = probabilities[:, spam_index]
    labels = np.where(spam_scores >= threshold, "spam", "ham")
    inference_seconds = perf_counter() - t_inf

    predictions = pd.DataFrame({
        "record_id": val_df["record_id"].to_numpy(copy=True),
        "y_true": val_df["label"].to_numpy(copy=True),
        "y_pred": labels,
        "p_spam": spam_scores,
    })
    metrics = evaluate_predictions(predictions)

    started_at = datetime.now(timezone.utc)
    run_id = f"{started_at:%Y%m%dT%H%M%S%fZ}_{uuid4().hex[:8]}"

    run_dir: Path | None = None
    if output_dir is not None:
        run_dir = Path(output_dir) / dataset_variant / model_label / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        config_payload = {
            "model_label": model_label,
            "embedding_model": embedding_model,
            "preprocessing_variant": preprocessing_variants,
            "C": C,
            "class_weight": class_weight,
            "threshold": threshold,
            "embedding_dim": int(X_train.shape[1]),
        }
        (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        predictions.to_csv(run_dir / "predictions.csv", index=False)

    return EmbeddingExperimentResult(
        model_label=model_label,
        embedding_model=embedding_model,
        preprocessing_variants=preprocessing_variants,
        C=C,
        class_weight=class_weight,
        dataset_variant=dataset_variant,
        classifier=classifier,
        predictions=predictions,
        metrics=metrics,
        encode_train_seconds=encode_train_seconds,
        encode_val_seconds=encode_val_seconds,
        train_seconds=train_seconds,
        inference_seconds=inference_seconds,
        run_id=run_id,
        output_dir=run_dir,
    )
