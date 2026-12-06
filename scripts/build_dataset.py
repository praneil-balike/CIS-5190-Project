#!/usr/bin/env python3
"""Build shared train/val/test splits from starter and scraped URLs.

Usage (from repo root):
    python3 scripts/build_dataset.py [--scraped data/url_*.csv ...]

Outputs in data/: train.csv, val.csv, test_local.csv (url, headline, label, source),
test_local_urls.csv (for course/eval_project_b.py), stats.json.
"""

import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd
from sklearn.model_selection import train_test_split


def to_headline(link: str) -> str:
    """URL or /some-headline -> lowercase headline words, matching the evaluator."""
    segments = [s for s in urlparse(link.strip()).path.split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = re.sub(r"\.(html?|shtml|php)$", "", last, flags=re.IGNORECASE)
    words = [w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w)]
    return " ".join(words).lower()


def label_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return ""


def load(starter: Path, scraped: list) -> pd.DataFrame:
    frames = [pd.read_csv(starter).assign(source="starter")]
    for path in scraped:
        if path.exists():
            frames.append(pd.read_csv(path).assign(source=path.stem))
        else:
            print(f"Note: {path} not found, skipping.")
    df = pd.concat(frames, ignore_index=True).dropna(subset=["url"])
    df["label"] = df["url"].map(label_from_url)
    df["headline"] = df["url"].map(to_headline)
    return df


def clean(df: pd.DataFrame, min_words: int) -> pd.DataFrame:
    n = len(df)
    df = df[df["label"] != ""]
    df = df[df["headline"].str.split().str.len() >= min_words]
    # drop headlines seen under both labels
    n_labels = df.groupby("headline")["label"].transform("nunique")
    df = df[n_labels == 1]
    # dedup by headline; starter rows kept first
    df = df.drop_duplicates(subset="headline", keep="first")
    print(f"Cleaned: {n} -> {len(df)} rows")
    return df.reset_index(drop=True)


def split(df: pd.DataFrame, test_frac: float, val_frac: float, seed: int):
    starter = df[df["source"] == "starter"]
    rest, test = train_test_split(starter, test_size=test_frac,
                                  stratify=starter["label"], random_state=seed)
    pool = pd.concat([rest, df[df["source"] != "starter"]])
    train, val = train_test_split(pool, test_size=val_frac,
                                  stratify=pool["label"], random_state=seed)
    return train, val, test


def describe(df: pd.DataFrame) -> dict:
    words = df["headline"].str.split().str.len()
    return {"n": len(df),
            "labels": df["label"].value_counts().to_dict(),
            "sources": df["source"].value_counts().to_dict(),
            "mean_words": words.groupby(df["label"]).mean().round(2).to_dict()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--starter", type=Path, default=Path("course/url_train.csv"))
    p.add_argument("--scraped", type=Path, nargs="*", default=sorted(Path("data").glob("url_*.csv")))
    p.add_argument("--outdir", type=Path, default=Path("data"))
    p.add_argument("--test-frac", type=float, default=0.15,
                   help="fraction of starter rows held out as test_local")
    p.add_argument("--val-frac", type=float, default=0.15,
                   help="fraction of remaining rows used as val")
    p.add_argument("--min-words", type=int, default=1, help="minimum headline words")
    p.add_argument("--seed", type=int, default=5190)
    args = p.parse_args()

    df = clean(load(args.starter, args.scraped), args.min_words)
    train, val, test = split(df, args.test_frac, args.val_frac, args.seed)

    args.outdir.mkdir(parents=True, exist_ok=True)
    cols = ["url", "headline", "label", "source"]
    train[cols].to_csv(args.outdir / "train.csv", index=False)
    val[cols].to_csv(args.outdir / "val.csv", index=False)
    test[cols].to_csv(args.outdir / "test_local.csv", index=False)
    test[["url"]].to_csv(args.outdir / "test_local_urls.csv", index=False)

    stats = {"seed": args.seed, "train": describe(train),
             "val": describe(val), "test_local": describe(test)}
    (args.outdir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # check reduction is stable on /some-headline input
    reduced = "/" + test["headline"].str.replace(" ", "-")
    assert (reduced.map(to_headline) == test["headline"]).all()


if __name__ == "__main__":
    main()
