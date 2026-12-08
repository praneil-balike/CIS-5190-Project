"""Descriptive error analysis on frozen, already generated predictions."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def run(path, output):
    frame = pd.read_csv(path)
    y = (frame.label == "NBC").to_numpy()
    names = [name for name in ("minilm", "tfidf", "baseline", "stylometric",
                              "static_average", "logistic_stack", "residual") if "p_" + name in frame]
    p = {name: frame["p_" + name].to_numpy() for name in names}
    wrong = {name: (values >= 0.5) != y for name, values in p.items()}
    pairs = {}
    for a, b in combinations(names, 2):
        pairs[f"{a}:{b}"] = {
            "prediction_correlation": float(np.corrcoef(p[a], p[b])[0, 1]),
            "error_correlation": float(np.corrcoef(wrong[a], wrong[b])[0, 1]),
            "joint_error_rate": float(np.mean(wrong[a] & wrong[b])),
            "accuracy_a_when_b_wrong": float(np.mean(~wrong[a][wrong[b]])) if wrong[b].any() else None,
            "oracle_accuracy": float(np.mean(~wrong[a] | ~wrong[b])),
        }
    baseline = p["baseline"]
    confidence = np.abs(baseline - 0.5)
    disagreement = np.abs(p["minilm"] - p["tfidf"])
    subgroups = {}
    for name, values, edges in (("baseline_confidence", confidence, [0, 0.1, 0.25, 0.4, 0.5]),
                                 ("base_disagreement", disagreement, [0, 0.1, 0.25, 0.5, 1.0])):
        for lower, upper in zip(edges, edges[1:]):
            mask = (values >= lower) & (values < upper if upper < edges[-1] else values <= upper)
            if not mask.any():
                continue
            subgroups[f"{name}:{lower:.2f}-{upper:.2f}"] = {
                "rows": int(mask.sum()),
                "baseline_accuracy": float(np.mean(~wrong["baseline"][mask])),
                "residual_accuracy": float(np.mean(~wrong["residual"][mask])),
            }
    report = {"pairs": pairs, "subgroups": subgroups}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path,
                        default=Path("results/residual_ensemble/test_predictions.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/residual_ensemble/detailed_error_analysis.json"))
    args = parser.parse_args()
    run(args.predictions, args.output)
