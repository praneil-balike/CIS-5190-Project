"""Offline source and content audit; no URL metadata enters model features."""
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from audit_distribution import kind
from expand_dataset import HoldoutIndex


OUT = Path("results/final_sprint")
sets = {
    "course_starter": pd.concat([pd.read_csv(f"data/{name}.csv") for name in
                                  ("train", "val", "test_local")], ignore_index=True).query("source == 'starter'"),
    "shared_20k_train": pd.read_csv("data/train.csv"),
    "expanded_40k_new": pd.read_csv("data/expanded_balanced_v1.csv"),
    "expanded_38k_train_new": pd.read_csv("data/expanded_train_v1.csv"),
}
report = {}
for name, frame in sets.items():
    frame = frame.copy()
    frame["content_type"] = frame.url.map(kind)
    frame["category"] = frame.url.map(lambda u: urlsplit(u).path.strip("/").split("/")[0])
    frame["word_count"] = frame.headline.str.split().str.len()
    report[name] = {
        "rows": len(frame),
        "label_type": {f"{a}:{b}": int(n) for (a, b), n in
                       frame.groupby(["label", "content_type"]).size().items()},
        "mean_words": {label: round(float(group.word_count.mean()), 3)
                       for label, group in frame.groupby("label")},
        "vocabulary_size": int(len(set(word for text in frame.headline for word in str(text).split()))),
        "exact_duplicate_headlines": int(frame.headline.duplicated().sum()),
        "top_categories": {label: group.category.value_counts().head(8).to_dict()
                           for label, group in frame.groupby("label")},
        "periods": frame.period.value_counts().head(12).to_dict() if "period" in frame else "unavailable_from_URL",
    }
frozen = pd.concat([pd.read_csv("data/val.csv"), pd.read_csv("data/test_local.csv")], ignore_index=True)
index = HoldoutIndex(frozen.headline.tolist())
report["near_duplicate_leakage"] = {
    "train_rows_similar_to_frozen_holdouts_jaccard_0_8": int(sum(
        index.overlaps(text) for text in sets["shared_20k_train"].headline)),
    "expanded_rows_similar_to_frozen_holdouts_jaccard_0_8": int(sum(
        index.overlaps(text) for text in sets["expanded_40k_new"].headline)),
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "distribution_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k: {"rows": v["rows"], "label_type": v["label_type"],
                       "mean_words": v["mean_words"]} for k, v in report.items()
                  if "rows" in v}, indent=2))
print(report["near_duplicate_leakage"])
