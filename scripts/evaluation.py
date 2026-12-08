"""Shared held-out classification metrics and paired comparisons."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, log_loss, brier_score_loss, confusion_matrix)


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision": precision, "recall": recall, "f1": f1,
            "roc_auc": roc_auc_score(y, p), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p), "confusion_matrix": confusion_matrix(y, pred).tolist()}


def paired(y, baseline, candidate, seed=5190, bootstraps=2000):
    y = np.asarray(y, dtype=int)
    a = (np.asarray(baseline) >= 0.5) == y
    b = (np.asarray(candidate) >= 0.5) == y
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(y), (bootstraps, len(y)))
    differences = (b.astype(float) - a.astype(float))[draws].mean(axis=1)
    return {"baseline_only_correct": only_a, "candidate_only_correct": only_b,
            "mcnemar_exact_p": binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue
            if only_a + only_b else 1.0,
            "accuracy_delta": float(np.mean(b) - np.mean(a)),
            "accuracy_delta_ci95": np.quantile(differences, [0.025, 0.975]).tolist()}


def save_predictions(path, texts, labels, probabilities):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["headline", "label", "p_nbc"])
        writer.writerows(zip(texts, labels, probabilities))
