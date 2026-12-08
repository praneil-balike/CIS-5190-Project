"""Freeze an independent expansion holdout with near-duplicate groups intact."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from expand_dataset import shingles, rows


def groups(headlines, labels, threshold=0.8):
    parent = list(range(len(headlines)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        parent[root(j)] = root(i)
    inverted = defaultdict(set)
    pieces = []
    for i, headline in enumerate(headlines):
        current = shingles(headline)
        candidates = Counter(j for piece in current for j in inverted.get((labels[i], piece), ()))
        for j, intersection in candidates.items():
            if intersection / len(current | pieces[j]) >= threshold:
                union(i, j)
        pieces.append(current)
        for piece in current:
            if len(inverted[labels[i], piece]) < 100:
                inverted[labels[i], piece].add(i)
    return [root(i) for i in range(len(headlines))]


def write(path, data, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(data)


def run(input_path, train_path, holdout_path, seed=5190, folds=10):
    if train_path.exists() or holdout_path.exists():
        raise FileExistsError("Frozen expansion files already exist; choose a new versioned path")
    data = rows(input_path)
    if len({r["headline"] for r in data}) != len(data):
        raise ValueError("Expansion contains duplicate headlines")
    component = groups([r["headline"] for r in data], [r["label"] for r in data])
    holdout_groups = set()
    for group in set(component):
        digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
        if int.from_bytes(digest[:8], "big") % folds == 0:
            holdout_groups.add(group)
    training = [row for row, group in zip(data, component) if group not in holdout_groups]
    holdout = [row for row, group in zip(data, component) if group in holdout_groups]
    columns = list(data[0])
    write(train_path, training, columns)
    write(holdout_path, holdout, columns)
    report = {"source": str(input_path), "source_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
              "seed": seed, "folds": folds, "near_duplicate_jaccard": 0.8,
              "train_rows": len(training), "holdout_rows": len(holdout),
              "train_label_type": dict(Counter(r["label"] + ":" + r["content_type"] for r in training)),
              "holdout_label_type": dict(Counter(r["label"] + ":" + r["content_type"] for r in holdout))}
    holdout_path.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/expanded_balanced_v1.csv"))
    parser.add_argument("--train", type=Path, default=Path("data/expanded_train_v1.csv"))
    parser.add_argument("--holdout", type=Path, default=Path("data/expanded_holdout_v1.csv"))
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()
    run(args.input, args.train, args.holdout, args.seed, args.folds)
