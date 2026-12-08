"""Evaluate a previously selected calibration model once on frozen local test."""
import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve

from audit_distribution import kind
from evaluation import metrics, paired
from language_models import LM_FEATURE_NAMES
from model_adapters import logit
from stylometric_features import FEATURE_NAMES, matrix
from train_residual_ensemble import feature_frame


def tree_limit(booster):
    try:
        return booster.best_iteration + 1
    except AttributeError:
        return booster.num_boosted_rounds()


def evaluate(split, base_path, style_path, meta_path, output):
    frame = pd.read_csv(split).fillna({"headline": ""})
    y = (frame.label == "NBC").astype(int).to_numpy()
    cached = pd.read_csv(base_path)
    if not frame.headline.equals(cached.headline) or not frame.label.equals(cached.label):
        raise ValueError("Cached team probabilities must align with test rows")
    base = {name: cached["p_" + name].to_numpy() for name in ("minilm", "tfidf")}
    with style_path.open("rb") as file:
        style = pickle.load(file)
    lm_features = style["lm"].transform(frame.headline)
    names = list(FEATURE_NAMES) + list(LM_FEATURE_NAMES)
    features = np.hstack([matrix(frame.headline), lm_features])
    style_indices = [names.index(n) for n in style["features"]]
    p_style = style["model"].predict_proba(features[:, style_indices])[:, 1]
    input_frame = frame[["headline", "label", "source"]].copy()
    for name, p in base.items():
        input_frame["p_" + name] = p
    input_frame["p_stylometric"] = p_style
    for name in ("word_log_ratio", "char_log_ratio", "abstract_log_ratio"):
        input_frame[name] = lm_features[:, LM_FEATURE_NAMES.index(name)]
    x, baseline = feature_frame(input_frame)
    with meta_path.open("rb") as file:
        meta = pickle.load(file)
    if list(x) != meta["features"]:
        raise ValueError("Meta feature mismatch")
    booster = meta["residual"]
    dtest = xgb.DMatrix(x, base_margin=logit(baseline))
    predictions = {"minilm": base["minilm"], "tfidf": base["tfidf"],
                   "baseline": baseline, "stylometric": p_style,
                   "static_average": np.column_stack([base["minilm"], base["tfidf"], p_style]).mean(axis=1),
                   "logistic_stack": meta["logistic"].predict_proba(logit(input_frame[
                       ["p_" + n for n in meta["probabilities"]]].to_numpy()))[:, 1],
                   "residual": booster.predict(dtest, iteration_range=(0, tree_limit(booster)))}
    summary = {name: metrics(y, p) for name, p in predictions.items()}
    comparisons = {name: paired(y, baseline, p) for name, p in predictions.items() if name != "baseline"}
    output.mkdir(parents=True, exist_ok=True)
    result = input_frame.copy()
    for name, p in predictions.items():
        result["p_" + name] = p
    result["type"] = frame.url.map(kind)
    result["period"] = frame.url.str.extract(r"/(20\d\d/\d\d)/")[0].fillna("unknown")
    result["word_count"] = frame.headline.str.split().str.len()
    result.to_csv(output / "test_predictions.csv", index=False)
    by_group = {}
    for column in ("source", "type"):
        for value, subset in result.groupby(column):
            indices = subset.index.to_numpy()
            by_group[f"{column}:{value}"] = {"rows": len(indices),
                "baseline_accuracy": float(((baseline[indices] >= 0.5) == y[indices]).mean()),
                "residual_accuracy": float(((predictions["residual"][indices] >= 0.5) == y[indices]).mean())}
    for label, condition in (("short_1_6", result.word_count <= 6),
                             ("medium_7_10", result.word_count.between(7, 10)),
                             ("long_11_plus", result.word_count >= 11)):
        indices = np.flatnonzero(condition)
        by_group[label] = {"rows": len(indices),
            "baseline_accuracy": float(((baseline[indices] >= 0.5) == y[indices]).mean()),
            "residual_accuracy": float(((predictions["residual"][indices] >= 0.5) == y[indices]).mean())}
    errors = {}
    for name, p in predictions.items():
        if name == "baseline":
            continue
        errors[name] = {"prediction_correlation": float(np.corrcoef(baseline, p)[0, 1]),
                        "error_correlation": float(np.corrcoef((baseline >= 0.5) != y, (p >= 0.5) != y)[0, 1]),
                        "joint_error_rate": float(np.mean(((baseline >= 0.5) != y) & ((p >= 0.5) != y)))}
    base_correct = (baseline >= 0.5) == y
    residual_correct = (predictions["residual"] >= 0.5) == y
    (output / "corrected.csv").write_text(result.loc[~base_correct & residual_correct,
        ["headline", "label", "p_baseline", "p_residual"]].to_csv(index=False))
    (output / "overridden.csv").write_text(result.loc[base_correct & ~residual_correct,
        ["headline", "label", "p_baseline", "p_residual"]].to_csv(index=False))
    (output / "test_metrics.json").write_text(json.dumps({"metrics": summary, "paired_vs_baseline": comparisons,
        "subgroups": by_group, "error_analysis": errors,
        "oracle_baseline_style_accuracy": float(np.mean(base_correct | ((p_style >= 0.5) == y)))}, indent=2))
    fig, ax = plt.subplots(figsize=(5, 5))
    for name in ("baseline", "stylometric", "residual"):
        fraction, mean = calibration_curve(y, predictions[name], n_bins=10, strategy="quantile")
        ax.plot(mean, fraction, marker="o", label=name)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax.set(xlabel="Mean predicted P(NBC)", ylabel="Observed NBC fraction", title="Local test calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "calibration.png", dpi=160)
    print(json.dumps({k: {"accuracy": v["accuracy"], "log_loss": v["log_loss"]}
                      for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=Path("data/test_local.csv"))
    parser.add_argument("--base", type=Path, default=Path("results/residual_ensemble/test_base.csv"))
    parser.add_argument("--style", type=Path, default=Path("results/stylometric/model.pkl"))
    parser.add_argument("--meta", type=Path, default=Path("results/residual_ensemble/calibration_models.pkl"))
    parser.add_argument("--output", type=Path, default=Path("results/residual_ensemble"))
    args = parser.parse_args()
    evaluate(args.split, args.base, args.style, args.meta, args.output)
