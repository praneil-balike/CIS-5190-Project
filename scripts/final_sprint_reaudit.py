"""Recompute prior meta scores on the disjoint calibration-held partition."""
from pathlib import Path
import pandas as pd
import numpy as np

from evaluation import paired
from sklearn.metrics import accuracy_score, log_loss


rows = []
for tag, file in (("20k_style", "results/residual_ensemble/calibration_predictions.csv"),
                  ("40k_style", "results/residual_ensemble_40k/calibration_predictions.csv")):
    frame = pd.read_csv(file)
    y = (frame.label == "NBC").to_numpy()
    baseline = frame.p_baseline.to_numpy()
    for candidate in ("baseline", "stylometric", "static_average", "logistic_stack", "residual"):
        column = "p_" + candidate
        if column not in frame:
            continue
        p = frame[column].to_numpy()
        for source, mask in (("all", np.ones(len(frame), dtype=bool)),
                             ("starter", (frame.source == "starter").to_numpy()),
                             ("url_2025", (frame.source == "url_2025").to_numpy()),
                             ("url_new", (frame.source == "url_new").to_numpy())):
            if not mask.any():
                continue
            row = {"style": tag, "candidate": candidate, "source": source,
                   "rows": int(mask.sum()),
                   "accuracy": accuracy_score(y[mask], p[mask] >= 0.5),
                   "log_loss": log_loss(y[mask], p[mask])}
            if candidate != "baseline":
                comparison = paired(y[mask], baseline[mask], p[mask], seed=5190)
                row.update({"corrected_baseline_errors": comparison["candidate_only_correct"],
                            "incorrectly_overturned": comparison["baseline_only_correct"],
                            "mcnemar_exact_p": comparison["mcnemar_exact_p"],
                            "accuracy_delta_ci95": str(comparison["accuracy_delta_ci95"])})
            rows.append(row)
output = Path("results/final_sprint/calibration_held_reaudit.csv")
output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(output, index=False)
print(pd.DataFrame(rows).query("source == 'all'")[["style", "candidate", "rows", "accuracy",
    "log_loss", "corrected_baseline_errors", "incorrectly_overturned"]].to_string(index=False))
