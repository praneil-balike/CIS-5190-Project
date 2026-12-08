"""Compare selected methods on evaluation-only rows and course-like type mix."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from evaluation import paired
from model_adapters import logit


OUT = Path("results/final_sprint")
holdout = pd.read_csv("data/expanded_holdout_v1.csv")
full = pd.read_csv(OUT / "full_expanded_holdout.csv")
style = pd.read_csv("results/stylometric_38k/independent_holdout_predictions.csv")
assert holdout.headline.equals(full.headline) and holdout.headline.equals(style.headline)
y = (holdout.label == "NBC").astype(int).to_numpy()
group = holdout.label + ":" + holdout.content_type.replace({"slideshow": "video"})
cal, ev = train_test_split(np.arange(len(y)), test_size=0.5, stratify=group, random_state=5191)
mini, tfidf, p_style = full.p_minilm.to_numpy(), full.p_tfidf.to_numpy(), style.p_nbc.to_numpy()
baseline = (mini + tfidf) / 2
stack_input = np.column_stack([logit(mini), logit(tfidf), logit(p_style)])
stack = LogisticRegression(C=1, max_iter=2000).fit(stack_input[cal], y[cal])
candidates = {
    "xue_full_50_50": baseline,
    "xue_full_minilm_only": mini,
    "style38k_only": p_style,
    "mini_style38k_50_50": (mini + p_style) / 2,
    "l2_stack_full_style38k": stack.predict_proba(stack_input)[:, 1],
}
pd.DataFrame({"headline": holdout.headline, "label": holdout.label,
              "partition": np.where(np.isin(np.arange(len(y)), ev), "evaluation", "calibration"),
              **{name: p for name, p in candidates.items()}}).to_csv(
                  OUT / "selected_probability_reference.csv", index=False)
mask = {
    "fox_article": (holdout.label == "FoxNews").to_numpy(),
    "nbc_article": ((holdout.label == "NBC") & (holdout.content_type == "article")).to_numpy(),
    "nbc_video": ((holdout.label == "NBC") & (holdout.content_type != "article")).to_numpy(),
}
rows = []
for name, p in candidates.items():
    row = {"candidate": name, "evaluation_rows": len(ev),
           "accuracy": accuracy_score(y[ev], p[ev] >= 0.5),
           "log_loss": log_loss(y[ev], p[ev])}
    group_accuracy = {}
    group_log_loss = {}
    for group_name, original_mask in mask.items():
        ids = ev[original_mask[ev]]
        row[group_name + "_rows"] = len(ids)
        row[group_name + "_accuracy"] = accuracy_score(y[ids], p[ids] >= 0.5)
        group_accuracy[group_name] = row[group_name + "_accuracy"]
        group_log_loss[group_name] = log_loss(y[ids], p[ids], labels=[0, 1])
    # Original course starter proportions: approximately balanced publishers,
    # with 42.2% of NBC URLs being video/slideshow.
    row["course_mix_accuracy"] = (0.5*group_accuracy["fox_article"] +
        0.5*(0.578*group_accuracy["nbc_article"] + 0.422*group_accuracy["nbc_video"]))
    row["course_mix_log_loss"] = (0.5*group_log_loss["fox_article"] +
        0.5*(0.578*group_log_loss["nbc_article"] + 0.422*group_log_loss["nbc_video"]))
    if name != "xue_full_50_50":
        comparison = paired(y[ev], baseline[ev], p[ev], seed=5191)
        row.update(comparison)
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(OUT / "selected_comparison.csv", index=False)
(OUT / "selected_parameters.json").write_text(json.dumps({"stack_c": 1.0,
    "stack_coef": stack.coef_[0].tolist(), "stack_intercept": float(stack.intercept_[0]),
    "calibration_rows": len(cal), "evaluation_rows": len(ev), "split_seed": 5191}, indent=2))
print(table[["candidate", "accuracy", "course_mix_accuracy", "log_loss",
             "fox_article_accuracy", "nbc_article_accuracy", "nbc_video_accuracy"]].to_string(index=False))
