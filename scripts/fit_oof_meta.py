"""Fit a final residual on verified all-model OOF rows; score frozen validation.

This is the rigorous alternative to preliminary 70/30 calibration splitting.
All base models must have independently generated held-out probabilities.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from evaluation import metrics, paired
from model_adapters import logit
from train_residual_ensemble import feature_frame


def run(oof_path, val_path, output):
    oof = pd.read_csv(oof_path)
    validation = pd.read_csv(val_path)
    if oof.headline.duplicated().any() or set(oof.headline) & set(validation.headline):
        raise ValueError("OOF and validation headline leakage")
    if not {"p_minilm", "p_tfidf", "p_stylometric", "fold"}.issubset(oof):
        raise ValueError("All three OOF base branches and fold provenance are required")
    x_train, p_train = feature_frame(oof)
    x_val, p_val = feature_frame(validation)
    if list(x_train) != list(x_val):
        raise ValueError("OOF and validation features differ")
    y_train = (oof.label == "NBC").astype(int).to_numpy()
    y_val = (validation.label == "NBC").astype(int).to_numpy()
    probabilities = [n for n in ("minilm", "tfidf", "cnn", "stylometric") if "p_"+n in oof]
    train_p = oof[["p_"+n for n in probabilities]].to_numpy()
    val_p = validation[["p_"+n for n in probabilities]].to_numpy()
    logistic = LogisticRegression(C=0.5, max_iter=2000).fit(logit(train_p), y_train)
    p_logistic = logistic.predict_proba(logit(val_p))[:, 1]
    residual = xgb.train({"objective": "binary:logistic", "eval_metric": "logloss", "max_depth": 2,
                          "eta": 0.02, "lambda": 15, "min_child_weight": 15,
                          "subsample": 0.8, "colsample_bytree": 0.8,
                          "tree_method": "hist", "seed": 5190, "nthread": 4},
                         xgb.DMatrix(x_train, label=y_train, base_margin=logit(p_train)),
                         num_boost_round=100)
    p_residual = residual.predict(xgb.DMatrix(x_val, base_margin=logit(p_val)))
    summary = {"baseline": metrics(y_val, p_val), "logistic_stack": metrics(y_val, p_logistic),
               "residual": metrics(y_val, p_residual)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "oof_meta_models.pkl").open("wb") as file:
        pickle.dump({"residual": residual, "logistic": logistic, "features": list(x_train),
                     "probabilities": probabilities}, file)
    pd.DataFrame({"headline": validation.headline, "label": validation.label,
                  "p_baseline": p_val, "p_logistic": p_logistic, "p_residual": p_residual}).to_csv(
                      output / "oof_validation_predictions.csv", index=False)
    (output / "oof_validation_metrics.json").write_text(json.dumps({"metrics": summary,
        "paired": paired(y_val, p_val, p_residual), "oof_rows": len(oof),
        "folds": sorted(oof.fold.unique().tolist())}, indent=2))
    print(json.dumps({k: v["accuracy"] for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", type=Path, default=Path("results/oof/oof_all.csv"))
    parser.add_argument("--val", type=Path, default=Path("results/residual_ensemble/val_meta.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/residual_ensemble"))
    args = parser.parse_args()
    run(args.oof, args.val, args.output)
