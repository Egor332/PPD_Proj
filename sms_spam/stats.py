"""Paired uncertainty estimates for models evaluated on the same records."""

from collections.abc import Callable

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_score, recall_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def spam_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, pos_label="spam", zero_division=0))


def spam_precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(precision_score(y_true, y_pred, pos_label="spam", zero_division=0))


def spam_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(recall_score(y_true, y_pred, pos_label="spam", zero_division=0))


def _spam_f1_from_masks(true_spam: np.ndarray, pred_spam: np.ndarray) -> np.ndarray:
    """Vectorized spam F1 for a (resamples, records) matrix of boolean masks."""
    tp = (true_spam & pred_spam).sum(axis=1)
    fp = (~true_spam & pred_spam).sum(axis=1)
    fn = (true_spam & ~pred_spam).sum(axis=1)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator > 0)


def _bootstrap_indices(n_records: int, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_records, size=(n_resamples, n_records))


def bootstrap_metric(
    y_true, y_pred, *, n_resamples: int = 10_000, seed: int = 42, alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap interval of spam F1 for one model."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    indices = _bootstrap_indices(len(y_true), n_resamples, seed)
    scores = _spam_f1_from_masks(y_true[indices] == "spam", y_pred[indices] == "spam")
    low, high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return {"f1_spam": spam_f1(y_true, y_pred), "ci_low": float(low), "ci_high": float(high)}


def paired_bootstrap_difference(
    y_true, pred_base, pred_new, *,
    n_resamples: int = 10_000, seed: int = 42, alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile interval of F1(new) - F1(base), resampling the same records for both."""
    y_true, pred_base, pred_new = map(np.asarray, (y_true, pred_base, pred_new))
    if not len(y_true) == len(pred_base) == len(pred_new):
        raise ValueError("All prediction arrays must describe the same records.")
    indices = _bootstrap_indices(len(y_true), n_resamples, seed)
    true_spam = y_true[indices] == "spam"
    differences = (
        _spam_f1_from_masks(true_spam, pred_new[indices] == "spam")
        - _spam_f1_from_masks(true_spam, pred_base[indices] == "spam")
    )
    low, high = np.quantile(differences, [alpha / 2, 1 - alpha / 2])
    return {
        "f1_base": spam_f1(y_true, pred_base),
        "f1_new": spam_f1(y_true, pred_new),
        "delta_f1": spam_f1(y_true, pred_new) - spam_f1(y_true, pred_base),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_delta_le_0": float((differences <= 0).mean()),
    }


def mcnemar_exact(y_true, pred_base, pred_new) -> dict[str, float]:
    """Exact McNemar test on discordant correct/incorrect decisions."""
    y_true, pred_base, pred_new = map(np.asarray, (y_true, pred_base, pred_new))
    base_ok, new_ok = pred_base == y_true, pred_new == y_true
    fixed = int((~base_ok & new_ok).sum())
    broken = int((base_ok & ~new_ok).sum())
    discordant = fixed + broken
    p_value = 1.0 if discordant == 0 else binomtest(fixed, n=discordant, p=0.5).pvalue
    return {"fixed": fixed, "broken": broken, "mcnemar_p": float(p_value)}
