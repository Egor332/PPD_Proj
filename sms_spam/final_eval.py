"""Validation-based selection, final test evaluation and grouped cross-validation."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from sms_spam.audit import normalize_for_audit
from sms_spam.config import ExperimentConfig
from sms_spam.data import PROJECT_ROOT
from sms_spam.evaluation import evaluate_predictions
from sms_spam.preprocessing import transform_texts

MILESTONE4_RESULTS_DIR = PROJECT_ROOT / "reports" / "milestone4"
EMBEDDING_CACHE_DIR = PROJECT_ROOT / ".cache" / "embeddings"


def apply_variants(texts, variants: Sequence[str] = ()) -> list[str]:
    """Apply deterministic preprocessing variants in the given order."""
    result = list(texts)
    for variant in variants:
        result = transform_texts(result, variant=variant)
    return result


def variant_label(variants: Sequence[str]) -> str:
    return "+".join(variants) or "raw"


@dataclass(frozen=True)
class Candidate:
    """A model configuration; `features` names the input matrix it is trained on."""

    name: str
    family: str
    features: str
    build: Callable[[], object]
    settings: dict[str, object] = field(default_factory=dict)


def tfidf_candidate(name: str, variants: Sequence[str], config: ExperimentConfig) -> Candidate:
    def build() -> Pipeline:
        steps = []
        if variants:
            steps.append(("preprocessing", FunctionTransformer(
                apply_variants, kw_args={"variants": tuple(variants)}, validate=False,
            )))
        steps.extend([
            ("tfidf", TfidfVectorizer(**asdict(config.tfidf))),
            ("classifier", LogisticRegression(**asdict(config.logistic_regression))),
        ])
        return Pipeline(steps)

    return Candidate(name, "tfidf_logreg", "text", build, {
        "preprocessing": list(variants), "tfidf": asdict(config.tfidf),
        "logistic_regression": asdict(config.logistic_regression),
    })


def majority_candidate() -> Candidate:
    return Candidate("B0", "majority", "text", lambda: DummyClassifier(strategy="most_frequent"))


def embedding_candidate(
    name: str, variants: Sequence[str], *, embedding_model: str, C: float,
    class_weight: str | None,
) -> Candidate:
    def build() -> LogisticRegression:
        return LogisticRegression(
            C=C, class_weight=class_weight, solver="lbfgs", max_iter=2000, random_state=42,
        )

    return Candidate(name, "embedding_logreg", f"emb:{variant_label(variants)}", build, {
        "embedding_model": embedding_model, "preprocessing": list(variants),
        "C": C, "class_weight": class_weight, "solver": "lbfgs", "max_iter": 2000,
    })


def embed_records(
    encoder, records: pd.DataFrame, variants: Sequence[str] = (), *,
    cache_dir: Path | None = EMBEDDING_CACHE_DIR,
) -> tuple[np.ndarray, float]:
    """Encode records with a frozen encoder, caching vectors by record ID."""
    cache_path, cached = None, {}
    if cache_dir is not None:
        safe_model = encoder.model_name.replace("/", "__")
        cache_path = Path(cache_dir) / f"{safe_model}__{variant_label(variants)}.npz"
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as stored:
                cached = dict(zip(stored["record_ids"].tolist(), stored["vectors"]))
            if set(records["record_id"]).issubset(cached):
                return np.stack([cached[i] for i in records["record_id"]]).astype(np.float32), 0.0

    start = perf_counter()
    vectors = encoder.transform(apply_variants(records["text"], variants))
    seconds = perf_counter() - start
    if cache_path is not None:
        cached.update(zip(records["record_id"].tolist(), vectors))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path, record_ids=np.array(list(cached)), vectors=np.stack(list(cached.values())),
        )
    return vectors, seconds


def _scores(model, X) -> np.ndarray:
    spam_index = list(model.classes_).index("spam")
    return model.predict_proba(X)[:, spam_index]


def fit_predict(
    candidate: Candidate, X_train, y_train, X_eval, eval_records: pd.DataFrame, *,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, float, float]:
    """Fit on training inputs only and return record-level predictions and timings."""
    model = candidate.build()
    start = perf_counter()
    model.fit(X_train, y_train)
    train_seconds = perf_counter() - start

    start = perf_counter()
    scores = _scores(model, X_eval)
    labels = (
        model.predict(X_eval) if candidate.family == "majority"
        else np.where(scores >= threshold, "spam", "ham")
    )
    inference_seconds = perf_counter() - start
    predictions = pd.DataFrame({
        "record_id": eval_records["record_id"].to_numpy(copy=True),
        "y_true": eval_records["label"].to_numpy(copy=True),
        "y_pred": labels,
        "p_spam": scores,
    })
    return predictions, train_seconds, inference_seconds


def evaluate_candidates(
    candidates: Sequence[Candidate],
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: dict[str, tuple[object, object]],
    *,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Train each candidate on `train` and score it on `evaluation`.

    `features` maps a candidate's feature name to (train inputs, evaluation inputs).
    """
    rows, predictions = [], {}
    for candidate in candidates:
        X_train, X_eval = features[candidate.features]
        preds, train_seconds, inference_seconds = fit_predict(
            candidate, X_train, train["label"], X_eval, evaluation, threshold=threshold,
        )
        metrics = evaluate_predictions(preds)
        predictions[candidate.name] = preds
        rows.append({
            "model": candidate.name, "family": candidate.family,
            **{k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            "train_seconds": train_seconds,
            "inference_ms_per_message": 1000 * inference_seconds / len(preds),
            **{f"setting_{k}": v for k, v in candidate.settings.items()
               if k in ("preprocessing", "C", "class_weight", "embedding_model")},
        })
    return pd.DataFrame(rows), predictions


def near_duplicate_groups(
    records: pd.DataFrame, *, similarity_threshold: float = 0.90, min_length: int = 40,
    min_length_ratio: float = 0.80,
) -> np.ndarray:
    """Group normalized duplicates and audit-style near-duplicate candidates (union-find)."""
    normalized = records["text"].map(normalize_for_audit).tolist()
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)

    first_index: dict[str, int] = {}
    for i, text in enumerate(normalized):
        if text in first_index:
            union(i, first_index[text])
        else:
            first_index[text] = i

    eligible = [i for i, text in enumerate(normalized) if len(text) >= min_length]
    if len(eligible) > 1:
        vectors = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), lowercase=False,
        ).fit_transform([normalized[i] for i in eligible])
        for start in range(0, len(eligible), 256):
            similarities = (vectors[start:start + 256] @ vectors.T).tocoo()
            for row, column, value in zip(similarities.row, similarities.col, similarities.data):
                left, right = eligible[start + row], eligible[column]
                if left >= right or value < similarity_threshold:
                    continue
                lengths = (len(normalized[left]), len(normalized[right]))
                if min(lengths) / max(lengths) >= min_length_ratio:
                    union(left, right)
    return np.array([find(i) for i in range(len(records))])


def grouped_cross_validation(
    candidates: Sequence[Candidate],
    records: pd.DataFrame,
    features: dict[str, object],
    *,
    n_splits: int = 5,
    seed: int = 42,
    groups: np.ndarray | None = None,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified, group-aware K-fold: each fold trains on K-1 parts and tests on one.

    Returns fold-level metrics and out-of-fold predictions for every candidate.
    """
    groups = near_duplicate_groups(records) if groups is None else groups
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = records["label"].to_numpy()
    rows, oof = [], []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(records, y, groups)):
        fold_records = records.iloc[test_idx]
        for candidate in candidates:
            X = features[candidate.features]
            X_train = [X[i] for i in train_idx] if isinstance(X, list) else X[train_idx]
            X_test = [X[i] for i in test_idx] if isinstance(X, list) else X[test_idx]
            preds, train_seconds, inference_seconds = fit_predict(
                candidate, X_train, y[train_idx], X_test, fold_records, threshold=threshold,
            )
            metrics = evaluate_predictions(preds)
            rows.append({
                "model": candidate.name, "fold": fold,
                "train_records": len(train_idx), "test_records": len(test_idx),
                "test_spam": int((y[test_idx] == "spam").sum()),
                **{k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                "train_seconds": train_seconds,
                "inference_ms_per_message": 1000 * inference_seconds / len(test_idx),
            })
            oof.append(preds.assign(model=candidate.name, fold=fold))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


def summarize_folds(
    fold_metrics: pd.DataFrame, *, reference: str | None = None,
    metrics: Sequence[str] = ("f1_spam", "precision_spam", "recall_spam", "macro_f1"),
) -> pd.DataFrame:
    """Mean and standard deviation over folds, plus paired fold differences to a reference."""
    summary = fold_metrics.groupby("model", sort=False)[list(metrics)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    if reference is not None:
        pivot = fold_metrics.pivot(index="fold", columns="model", values="f1_spam")
        deltas = pivot.sub(pivot[reference], axis=0)
        summary["delta_f1_mean"] = deltas.mean()
        summary["delta_f1_std"] = deltas.std()
        summary["folds_better"] = (deltas > 0).sum()
        summary["folds_worse"] = (deltas < 0).sum()
    return summary.reset_index()


def save_predictions(predictions: dict[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in predictions.items():
        frame.to_csv(directory / f"{name.replace('+', '_')}.csv", index=False, lineterminator="\n")


def text_subgroups(records: pd.DataFrame) -> pd.DataFrame:
    """Subgroup flags derived only from message text, used for stratified error analysis."""
    texts = records["text"]
    p1 = pd.Series(transform_texts(texts, variant="P1"), index=records.index)
    p2 = pd.Series(transform_texts(texts, variant="P2"), index=records.index)
    length = texts.str.len()
    return pd.DataFrame({
        "record_id": records["record_id"],
        "has_url": p1.ne(texts),
        "has_phone_or_shortcode": p2.ne(texts),
        "length_bin": pd.cut(length, [0, 50, 120, 10_000], labels=["<=50", "51-120", ">120"]),
    })
