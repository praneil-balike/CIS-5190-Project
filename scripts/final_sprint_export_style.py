"""Export the independent 38k stylometric model as portable primitives."""
import argparse
import json
import pickle
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from export_payload import convert_lm, trees
from portable_runtime import lm_features, portable_logit, portable_sigmoid, tree_margin
from stylometric_features import abstract_tokens, extract, tokens


def run(model_path, reference_path, output):
    with model_path.open("rb") as file:
        package = pickle.load(file)
    style_trees, style_base = trees(package["model"].get_booster())
    payload = {
        "style_features": package["features"],
        "style_trees": style_trees,
        "style_base_score": style_base,
        "lms": {key: convert_lm(value) for key, value in package["lm"].models.items()},
    }
    frame = pd.read_csv(reference_path).head(100)
    predicted = []
    for headline in frame.headline:
        values = {**extract(headline), **lm_features(headline, payload["lms"], tokens, abstract_tokens)}
        vector = [float(np.float32(values[name])) for name in payload["style_features"]]
        predicted.append(portable_sigmoid(tree_margin(vector, style_trees, portable_logit(style_base))))
    np.testing.assert_allclose(predicted, frame.p_nbc, rtol=1e-5, atol=1e-5)
    output.parent.mkdir(parents=True, exist_ok=True)
    blob = zlib.compress(pickle.dumps(payload, protocol=4), level=9)
    output.write_bytes(blob)
    print(json.dumps({"payload_bytes": len(blob), "trees": len(style_trees), "equivalence_rows": len(frame)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("results/stylometric_38k/model.pkl"))
    parser.add_argument("--reference", type=Path, default=Path("results/stylometric_38k/independent_holdout_predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/final_sprint/style38k_payload.bin"))
    args = parser.parse_args()
    run(args.model, args.reference, args.output)
