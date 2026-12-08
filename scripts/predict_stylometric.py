"""Evaluate a trained independent model on an untouched labeled split."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import metrics, save_predictions
from language_models import LM_FEATURE_NAMES
from stylometric_features import FEATURE_NAMES, matrix


def run(model_path, split_path, output):
    frame = pd.read_csv(split_path).fillna({"headline": ""})
    with model_path.open("rb") as file:
        package = pickle.load(file)
    features = np.hstack([matrix(frame.headline), package["lm"].transform(frame.headline)])
    names = list(FEATURE_NAMES) + list(LM_FEATURE_NAMES)
    selected = [names.index(name) for name in package["features"]]
    p = package["model"].predict_proba(features[:, selected])[:, 1]
    result = metrics((frame.label == "NBC").astype(int), p)
    save_predictions(output, frame.headline, frame.label, p)
    output.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.split, args.output)
