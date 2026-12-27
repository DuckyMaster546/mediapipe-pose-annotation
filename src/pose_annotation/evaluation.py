"""Classification metrics matching the study's evaluation."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Weighted precision, recall and F1 plus Cohen's kappa.

    Weighted averaging matches the original notebook. Undefined per-class
    precision/recall (classes never predicted) are counted as 0, as scikit-learn
    does by default.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
            "accuracy": float((y_true == y_pred).mean()),
        }
