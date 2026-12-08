"""Export XGBoost trees and class-conditional LMs as dependency-free primitives."""
import argparse
import json
import pickle
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from portable_runtime import portable_predict_one
from stylometric_features import extract, tokens, abstract_tokens
from train_residual_ensemble import feature_frame


def trees(booster, limit=None):
    document = json.loads(booster.save_raw(raw_format="json"))
    model = document["learner"]["gradient_booster"]["model"]
    raw = model["trees"][:limit]
    if any(any(value != 0 for value in tree["split_type"]) for tree in raw):
        raise ValueError("Categorical splits are unsupported by portable inference")
    compact = [{"left": t["left_children"], "right": t["right_children"],
                "feature": t["split_indices"], "condition": t["split_conditions"],
                "default_left": t["default_left"]} for t in raw]
    base = json.loads(document["learner"]["learner_model_param"]["base_score"])[0]
    return compact, float(base)


def convert_lm(lm):
    return {"order": lm.order, "alpha": lm.alpha, "vocab": lm.vocab,
            "ngrams": [{k: dict(v) for k, v in level.items()} for level in lm.ngrams],
            "totals": [dict(level) for level in lm.totals]}


def run(style_path, meta_path, val_path, destination):
    with style_path.open("rb") as file:
        style = pickle.load(file)
    with meta_path.open("rb") as file:
        meta = pickle.load(file)
    style_trees, style_base = trees(style["model"].get_booster())
    residual = meta["residual"]
    try:
        limit = residual.best_iteration + 1
    except AttributeError:
        limit = residual.num_boosted_rounds()
    residual_trees, _ = trees(residual, limit)
    payload = {"style_features": style["features"], "meta_features": meta["features"],
               "style_trees": style_trees, "style_base_score": style_base,
               "residual_trees": residual_trees,
               "lms": {key: convert_lm(value) for key, value in style["lm"].models.items()}}
    frame = pd.read_csv(val_path).head(100)
    portable = [portable_predict_one(r.headline, r.p_minilm, r.p_tfidf, payload,
                                     extract, tokens, abstract_tokens)
                for r in frame.itertuples()]
    np.testing.assert_allclose([v[1] for v in portable], frame.p_stylometric, rtol=1e-5, atol=1e-5)
    aligned = frame.copy()
    aligned["p_stylometric"] = [v[1] for v in portable]
    for index, text in enumerate(aligned.headline):
        from portable_runtime import lm_features
        values = lm_features(text, payload["lms"], tokens, abstract_tokens)
        for name in ("word_log_ratio", "char_log_ratio", "abstract_log_ratio"):
            aligned.loc[index, name] = values[name]
    x, p0 = feature_frame(aligned)
    reference = residual.predict(xgb.DMatrix(x, base_margin=np.log(np.clip(p0, 1e-6, 1-1e-6) /
        (1-np.clip(p0, 1e-6, 1-1e-6)))), iteration_range=(0, limit))
    np.testing.assert_allclose([v[0] for v in portable], reference, rtol=1e-5, atol=1e-5)
    destination.parent.mkdir(parents=True, exist_ok=True)
    blob = zlib.compress(pickle.dumps(payload, protocol=4), level=9)
    destination.write_bytes(blob)
    print(json.dumps({"bytes": len(blob), "style_trees": len(style_trees),
                      "residual_trees": len(residual_trees), "equivalence_rows": len(frame)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--style", type=Path, default=Path("results/stylometric/model.pkl"))
    parser.add_argument("--meta", type=Path, default=Path("results/residual_ensemble/calibration_models.pkl"))
    parser.add_argument("--val", type=Path, default=Path("results/residual_ensemble/val_meta.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/residual_ensemble/portable_payload.bin"))
    args = parser.parse_args()
    run(args.style, args.meta, args.val, args.output)
