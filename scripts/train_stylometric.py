"""Train an independent XGBoost model using cross-fitted LM features.

Validation selects trees and feature groups. The frozen local test is untouched.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from audit_distribution import kind
from evaluation import metrics, save_predictions
from language_models import ConditionalLM, LM_FEATURE_NAMES, crossfit
from stylometric_features import FEATURE_NAMES, matrix


GROUPS = {
    "length": ["word_count", "char_count", "mean_word_length"],
    "structural": [n for n in FEATURE_NAMES if n in (
        "word_count", "char_count", "mean_word_length", "word_length_variance",
        "max_word_length", "min_word_length", "unique_ratio", "repeat_count",
        "short_ratio", "long_ratio", "very_long_ratio")],
    "lexical": [n for n in FEATURE_NAMES if n not in ("content_ratio", "verbish_ratio", "adverbish_ratio", "function_bigrams", "content_run_max")],
    "grammar": list(FEATURE_NAMES),
    "word_lm": list(FEATURE_NAMES) + [n for n in LM_FEATURE_NAMES if n.startswith("word_")],
    "char_lm": list(FEATURE_NAMES) + [n for n in LM_FEATURE_NAMES if n.startswith("char_")],
    "abstract_lm": list(FEATURE_NAMES) + [n for n in LM_FEATURE_NAMES if n.startswith("abstract_")],
    "combined": list(FEATURE_NAMES) + list(LM_FEATURE_NAMES),
}


def train(train_path, val_path, output, folds=5, seed=5190, max_rows=None,
          expansion=None, source_weights=None, type_weights=None, source_include=None,
          exclude_expanded_videos=False, groups=None, drop_feature_prefix=None,
          balance_labels=False):
    train_df = pd.read_csv(train_path).fillna({"headline": ""})
    if expansion:
        extra = pd.read_csv(expansion).fillna({"headline": ""})
        train_df = pd.concat([train_df, extra], ignore_index=True)
        train_df = train_df.drop_duplicates("headline", keep="first")
    if source_include:
        train_df = train_df[train_df.source.isin(source_include)]
    if exclude_expanded_videos and "content_type" in train_df:
        train_df = train_df[~((train_df.source == "expanded_sitemap") &
                              (train_df.content_type.isin(["video", "slideshow"])))].copy()
    train_df = train_df.reset_index(drop=True)
    val_df = pd.read_csv(val_path).fillna({"headline": ""})
    if max_rows:
        train_df = train_df.groupby("label", group_keys=False).sample(frac=1, random_state=seed).head(max_rows)
    train_text = train_df.headline.tolist()
    val_text = val_df.headline.tolist()
    y = (train_df.label == "NBC").astype(int).to_numpy()
    y_val = (val_df.label == "NBC").astype(int).to_numpy()
    source_weights = source_weights or {}
    type_weights = type_weights or {}
    content = train_df["content_type"] if "content_type" in train_df else train_df.url.map(kind)
    content = content.fillna(train_df.url.map(kind))
    weights = np.asarray([source_weights.get(source, 1.0) * type_weights.get(typ, 1.0)
                          for source, typ in zip(train_df.source, content)], dtype=float)
    if np.any(weights <= 0):
        raise ValueError("All source and content-type weights must be positive")
    if balance_labels:
        weights[y == 1] *= weights[y == 0].sum() / weights[y == 1].sum()
    if set(train_df.headline) & set(val_df.headline):
        raise ValueError("Normalized headline overlap between training and validation")
    fit_idx, select_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                           random_state=seed, stratify=y)
    fit_text = [train_text[i] for i in fit_idx]
    select_text = [train_text[i] for i in select_idx]
    fit_lm = ConditionalLM().fit(fit_text, y[fit_idx], weights[fit_idx])
    x_fit = np.hstack([matrix(fit_text), crossfit(fit_text, y[fit_idx], folds, seed, weights[fit_idx])])
    x_select = np.hstack([matrix(select_text), fit_lm.transform(select_text)])
    names = list(FEATURE_NAMES) + list(LM_FEATURE_NAMES)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    best = None
    active_groups = groups or tuple(GROUPS)
    for group in active_groups:
        selected = [n for n in GROUPS[group] if not drop_feature_prefix or
                    not n.startswith(drop_feature_prefix)]
        indices = [names.index(n) for n in selected]
        model = xgb.XGBClassifier(n_estimators=350, max_depth=3, learning_rate=0.04,
                                  reg_lambda=8, min_child_weight=8, subsample=0.8,
                                  colsample_bytree=0.8, objective="binary:logistic",
                                  eval_metric="logloss", tree_method="hist", random_state=seed,
                                  n_jobs=4, early_stopping_rounds=25)
        model.fit(x_fit[:, indices], y[fit_idx], sample_weight=weights[fit_idx],
                  eval_set=[(x_select[:, indices], y[select_idx])], verbose=False)
        p_train = model.predict_proba(x_fit[:, indices])[:, 1]
        p_val = model.predict_proba(x_select[:, indices])[:, 1]
        result = {"group": group, "features": len(indices), "trees": model.best_iteration + 1,
                  "train": metrics(y[fit_idx], p_train), "selection": metrics(y[select_idx], p_val)}
        rows.append(result)
        print(group, result["selection"]["accuracy"], result["selection"]["log_loss"], flush=True)
        if best is None or result["selection"]["log_loss"] < best[0]["selection"]["log_loss"] - 0.002:
            best = (result, model, selected, p_val)
    result, _, selected, _ = best
    full_lm = ConditionalLM().fit(train_text, y, weights)
    x_train = np.hstack([matrix(train_text), crossfit(train_text, y, folds, seed, weights)])
    x_val = np.hstack([matrix(val_text), full_lm.transform(val_text)])
    indices = [names.index(n) for n in selected]
    model = xgb.XGBClassifier(n_estimators=result["trees"], max_depth=3, learning_rate=0.04,
                              reg_lambda=8, min_child_weight=8, subsample=0.8,
                              colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss",
                              tree_method="hist", random_state=seed, n_jobs=4)
    model.fit(x_train[:, indices], y, sample_weight=weights)
    p_val = model.predict_proba(x_val[:, indices])[:, 1]
    with (output / "model.pkl").open("wb") as file:
        pickle.dump({"model": model, "lm": full_lm, "features": selected}, file)
    save_predictions(output / "validation_predictions.csv", val_text, val_df.label, p_val)
    # Permute on validation only; the metric is held-out log loss.
    importance = permutation_importance(model, x_val[:, indices], y_val,
                                        scoring="neg_log_loss", n_repeats=3, random_state=seed, n_jobs=1)
    ranked = sorted(zip(selected, importance.importances_mean), key=lambda v: -v[1])
    (output / "importance.json").write_text(json.dumps(ranked, indent=2))
    (output / "ablation.json").write_text(json.dumps(rows, indent=2))
    (output / "selection.json").write_text(json.dumps({"selected": result["group"], "features": selected,
                                                       "train_rows": len(train_df), "validation_rows": len(val_df),
                                                       "folds": folds, "seed": seed,
                                                       "expansion": str(expansion) if expansion else None,
                                                       "source_weights": source_weights, "type_weights": type_weights,
                                                       "source_include": source_include,
                                                       "exclude_expanded_videos": exclude_expanded_videos,
                                                       "groups": list(active_groups),
                                                       "drop_feature_prefix": drop_feature_prefix,
                                                       "balance_labels": balance_labels,
                                                       "selection": "stratified 20% of training split",
                                                       "frozen_validation": metrics(y_val, p_val)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/stylometric"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--expansion", type=Path)
    parser.add_argument("--source-weights", type=json.loads, default={})
    parser.add_argument("--type-weights", type=json.loads, default={})
    parser.add_argument("--source-include", help="Comma-separated source names to retain")
    parser.add_argument("--exclude-expanded-videos", action="store_true")
    parser.add_argument("--groups", default="", help="Comma-separated ablation groups; default all")
    parser.add_argument("--drop-feature-prefix")
    parser.add_argument("--balance-labels", action="store_true")
    args = parser.parse_args()
    train(args.train, args.val, args.output, args.folds, max_rows=args.max_rows,
          expansion=args.expansion, source_weights=args.source_weights, type_weights=args.type_weights,
          source_include=args.source_include.split(",") if args.source_include else None,
          exclude_expanded_videos=args.exclude_expanded_videos,
          groups=args.groups.split(",") if args.groups else None,
          drop_feature_prefix=args.drop_feature_prefix, balance_labels=args.balance_labels)
