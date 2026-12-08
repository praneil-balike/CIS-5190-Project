"""Write concise experiment tables and plots from saved, non-fabricated runs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


RUNS = {
    "20k_train": Path("results/stylometric"),
    "40k_weighted": Path("results/stylometric_40k"),
    "40k_unweighted": Path("results/stylometric_40k_unweighted"),
    "38k_train_with_independent_holdout": Path("results/stylometric_38k"),
}


def run():
    frame = pd.read_csv("data/val.csv")
    y = frame.label == "NBC"
    rows = []
    for name, directory in RUNS.items():
        selection = json.loads((directory / "selection.json").read_text())
        predictions = pd.read_csv(directory / "validation_predictions.csv")
        row = {"experiment": name, "train_rows": selection["train_rows"],
               "selected_group": selection["selected"],
               "validation_accuracy": selection["frozen_validation"]["accuracy"],
               "validation_log_loss": selection["frozen_validation"]["log_loss"]}
        for source in ("starter", "url_2025", "url_new"):
            mask = frame.source == source
            row[source + "_accuracy"] = float(((predictions.p_nbc[mask] >= 0.5) == y[mask]).mean())
        if (directory / "independent_holdout_predictions.metrics.json").exists():
            row["independent_holdout_accuracy"] = json.loads(
                (directory / "independent_holdout_predictions.metrics.json").read_text())["accuracy"]
        rows.append(row)
    output = Path("results/experiment_summary.csv")
    pd.DataFrame(rows).to_csv(output, index=False)
    ablation = json.loads((RUNS["20k_train"] / "ablation.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([r["group"] for r in ablation], [r["selection"]["accuracy"] for r in ablation])
    ax.set(ylabel="Internal train selection accuracy", ylim=(0.78, 0.91),
           title="Independent classifier feature-group ablation")
    ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig("results/stylometric/ablation.png", dpi=160)
    fig, ax = plt.subplots(figsize=(6, 4))
    for key in ("validation_accuracy", "starter_accuracy"):
        ax.plot([r["train_rows"] for r in rows[:2]], [r[key] for r in rows[:2]], marker="o", label=key)
    ax.set(xlabel="Training rows", ylabel="Accuracy", title="Observed expansion comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/learning_curve.png", dpi=160)
    print(output)


if __name__ == "__main__":
    run()
