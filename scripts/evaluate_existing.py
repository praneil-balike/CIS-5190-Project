"""Cache valid frozen-holdout outputs from train-only team checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import metrics
from model_adapters import load_torch_model, team_probabilities


def run(split, checkpoint, output, include_cnn=False):
    frame = pd.read_csv(split).fillna({"headline": ""})
    model = load_torch_model(checkpoint)
    probabilities = team_probabilities(model, frame.headline)
    if include_cnn:
        if split.stem != "test_local":
            raise ValueError("Committed CNN checkpoint trained on validation; only local test is eligible")
        probabilities.update(team_probabilities(load_torch_model(Path("submission")), frame.headline))
    result = frame[["headline", "label", "source"]].copy()
    for name, values in probabilities.items():
        result["p_" + name] = values
    if "minilm" in probabilities:
        result["p_baseline"] = (result.p_minilm + result.p_tfidf) / 2
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    y = (frame.label == "NBC").astype(int)
    summary = {name: metrics(y, values) for name, values in probabilities.items()}
    if "p_baseline" in result:
        summary["baseline"] = metrics(y, result.p_baseline)
    output.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=Path("data/val.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("submission/minilm_l12_submission3"))
    parser.add_argument("--output", type=Path, default=Path("results/residual_ensemble/val_base.csv"))
    parser.add_argument("--include-cnn", action="store_true")
    args = parser.parse_args()
    run(args.split, args.checkpoint, args.output, args.include_cnn)
