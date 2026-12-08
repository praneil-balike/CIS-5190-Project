"""Audit frozen splits; URL metadata is used only for offline diagnostics."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def kind(url):
    parts = urlsplit(url).path.lower().split("/")
    for name in ("video", "videos", "slideshow", "slideshows"):
        if name in parts:
            return "video" if name.startswith("video") else "slideshow"
    return "article"


def audit(files):
    report = {}
    identities = {}
    for path in files:
        rows = read(path)
        by_group = defaultdict(list)
        for row in rows:
            headline = " ".join(row["headline"].lower().split())
            by_group[(row["source"], row["label"], kind(row["url"]))].append(len(headline.split()))
            identities.setdefault(headline, []).append((path.stem, row["label"]))
        report[path.stem] = {
            "rows": len(rows),
            "groups": [{"source": s, "label": l, "type": t, "rows": len(v),
                        "mean_words": round(sum(v) / len(v), 3)}
                       for (s, l, t), v in sorted(by_group.items())],
        }
    report["cross_split_duplicates"] = sum(len({s for s, _ in v}) > 1 for v in identities.values())
    report["conflicting_labels"] = sum(len({l for _, l in v}) > 1 for v in identities.values())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="*", type=Path,
                        default=[Path("data/train.csv"), Path("data/val.csv"), Path("data/test_local.csv")])
    parser.add_argument("--output", type=Path, default=Path("results/distribution_audit.json"))
    args = parser.parse_args()
    result = audit(args.files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
