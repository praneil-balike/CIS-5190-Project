"""Preliminary calibration-split comparisons; rigorous stacking requires base OOF.

The residual booster receives baseline log odds as XGBoost base_margin for fit
and predict. Booster.predict already includes that margin; it is never added
again. This command does not use test_local for selection.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from evaluation import metrics, paired
from model_adapters import logit, sigmoid
from stylometric_features import extract


def feature_frame(frame):
    needed = {"p_minilm", "p_tfidf"}
    if not needed.issubset(frame):
        raise ValueError("Missing baseline probabilities; in-sample substitutes are forbidden")
    names = [n for n in ("minilm", "tfidf", "cnn", "stylometric") if "p_" + n in frame]
    p = np.column_stack([frame["p_" + name].to_numpy(dtype=float) for name in names])
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability values")
    features = {"logit_" + name: logit(p[:, i]) for i, name in enumerate(names)}
    features["mean_p"] = p.mean(axis=1)
    features["std_p"] = p.std(axis=1)
    for i, a in enumerate(names):
        for j in range(i+1, len(names)):
            features[f"diff_{a}_{names[j]}"] = p[:, i] - p[:, j]
    style = [extract(text) for text in frame.headline]
    for name in ("word_count", "mean_word_length", "function_ratio", "reporting_ratio",
                 "article_ratio", "preposition_ratio", "content_run_max"):
        features[name] = [r[name] for r in style]
    for name in ("word_log_ratio", "char_log_ratio", "abstract_log_ratio"):
        if name in frame:
            features[name] = frame[name].to_numpy(dtype=float)
    return pd.DataFrame(features), 0.5 * (p[:, names.index("minilm")] + p[:, names.index("tfidf")])


def fit_residual(x_train, y_train, p_train, x_eval, y_eval, p_eval, seed=5190):
    train_margin = logit(p_train)
    eval_margin = logit(p_eval)
    dtrain = xgb.DMatrix(x_train, label=y_train, base_margin=train_margin)
    deval = xgb.DMatrix(x_eval, label=y_eval, base_margin=eval_margin)
    booster = xgb.train({"objective": "binary:logistic", "eval_metric": "logloss", "max_depth": 2,
                         "eta": 0.02, "lambda": 15, "min_child_weight": 15, "subsample": 0.8,
                         "colsample_bytree": 0.8, "tree_method": "hist", "seed": seed, "nthread": 4},
                        dtrain, num_boost_round=150, evals=[(deval, "eval")],
                        early_stopping_rounds=20, verbose_eval=False)
    return booster, booster.predict(deval, iteration_range=(0, booster.best_iteration + 1))


def run(input_path, output, seed=5190):
    frame = pd.read_csv(input_path)
    if frame.headline.duplicated().any():
        raise ValueError("Duplicate headline in calibration input")
    y = (frame.label == "NBC").astype(int).to_numpy()
    x, baseline = feature_frame(frame)
    train, held = train_test_split(np.arange(len(frame)), test_size=0.30,
                                   stratify=y, random_state=seed)
    predictions = {"baseline": baseline[held], "minilm": frame.p_minilm.to_numpy()[held],
                   "tfidf": frame.p_tfidf.to_numpy()[held]}
    if "p_stylometric" in frame:
        predictions["stylometric"] = frame.p_stylometric.to_numpy()[held]
    probabilities = [name for name in ("minilm", "tfidf", "cnn", "stylometric")
                     if "p_" + name in frame]
    proba_train = frame[["p_" + name for name in probabilities]].to_numpy()[train]
    proba_held = frame[["p_" + name for name in probabilities]].to_numpy()[held]
    predictions["static_average"] = proba_held.mean(axis=1)
    logistic = LogisticRegression(C=0.5, max_iter=2000).fit(logit(proba_train), y[train])
    predictions["logistic_stack"] = logistic.predict_proba(logit(proba_held))[:, 1]
    plain = xgb.XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.03,
                              reg_lambda=15, min_child_weight=15, n_jobs=4, random_state=seed)
    plain.fit(logit(proba_train), y[train])
    predictions["xgb_outputs_only"] = plain.predict_proba(logit(proba_held))[:, 1]
    augmented = xgb.XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.03,
                                  reg_lambda=15, min_child_weight=15, n_jobs=4, random_state=seed)
    augmented.fit(x.iloc[train], y[train])
    predictions["xgb_augmented"] = augmented.predict_proba(x.iloc[held])[:, 1]
    residual, p_residual = fit_residual(x.iloc[train], y[train], baseline[train],
                                       x.iloc[held], y[held], baseline[held], seed)
    predictions["residual"] = p_residual
    # Explicitly test the offset contract by comparing predicted probability to margin.
    margin = residual.predict(xgb.DMatrix(x.iloc[held], base_margin=logit(baseline[held])),
                              output_margin=True, iteration_range=(0, residual.best_iteration + 1))
    np.testing.assert_allclose(sigmoid(margin), p_residual, rtol=1e-5, atol=1e-6)
    without_style = [c for c in x if "stylometric" not in c and not c.endswith("_ratio")]
    residual_small, p_small = fit_residual(x.iloc[train][without_style], y[train], baseline[train],
                                          x.iloc[held][without_style], y[held], baseline[held], seed)
    predictions["residual_no_style"] = p_small
    summary = {name: metrics(y[held], p) for name, p in predictions.items()}
    comparisons = {name: paired(y[held], predictions["baseline"], p, seed)
                   for name, p in predictions.items() if name != "baseline"}
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"headline": frame.headline.iloc[held].to_numpy(), "label": frame.label.iloc[held].to_numpy(),
                  "source": frame.source.iloc[held].to_numpy(), **{"p_" + k: v for k, v in predictions.items()}}).to_csv(
                      output / "calibration_predictions.csv", index=False)
    (output / "calibration_metrics.json").write_text(json.dumps({"metrics": summary,
        "paired_vs_baseline": comparisons, "selection": "70/30 validation calibration split; preliminary only",
        "seed": seed, "train_rows": len(train), "held_rows": len(held)}, indent=2))
    with (output / "calibration_models.pkl").open("wb") as file:
        pickle.dump({"residual": residual, "residual_no_style": residual_small,
                     "logistic": logistic, "plain": plain, "augmented": augmented,
                     "features": list(x), "probabilities": probabilities,
                     "train_indices": train, "held_indices": held}, file)
    print(json.dumps({name: {"accuracy": v["accuracy"], "log_loss": v["log_loss"]}
                      for name, v in summary.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/residual_ensemble"))
    parser.add_argument("--seed", type=int, default=5190)
    args = parser.parse_args()
    run(args.input, args.output, args.seed)
