"""Compare the four fixed grader candidates on frozen validation only."""
import csv
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from evaluation import metrics
from model_adapters import logit
from train_residual_ensemble import feature_frame


def residual(booster, features, baseline):
    try:
        trees = booster.best_iteration + 1
    except AttributeError:
        trees = booster.num_boosted_rounds()
    return booster.predict(xgb.DMatrix(features, base_margin=logit(baseline)),
                           iteration_range=(0, trees))


def run():
    rows = []
    for tag, directory in (("20k", Path("results/residual_ensemble")),
                           ("40k_weighted", Path("results/residual_ensemble_40k"))):
        frame = pd.read_csv(directory / "val_meta.csv")
        with (directory / "calibration_models.pkl").open("rb") as file:
            model = pickle.load(file)
        features, baseline = feature_frame(frame)
        names = ["minilm", "tfidf", "stylometric"]
        probabilities = frame[["p_" + n for n in names]].to_numpy()
        candidate = {
            "baseline": baseline,
            "residual": residual(model["residual"], features, baseline),
            "logistic_stack": model["logistic"].predict_proba(logit(probabilities))[:, 1],
            "static_blend": 0.6 * baseline + 0.4 * frame.p_stylometric.to_numpy(),
        }
        selected = ("baseline", "residual", "logistic_stack") if tag == "20k" else (
            "residual", "static_blend")
        y = (frame.label == "NBC").to_numpy()
        for name in selected:
            p = candidate[name]
            row = {"candidate": f"{name}_{tag}", "val_accuracy": metrics(y, p)["accuracy"],
                   "val_log_loss": metrics(y, p)["log_loss"]}
            for source in ("starter", "url_2025", "url_new"):
                mask = frame.source == source
                row[source + "_accuracy"] = float(np.mean((p[mask] >= 0.5) == y[mask]))
            rows.append(row)
    output = Path("results/grader_candidate_validation.csv")
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run()
