"""Join fold-specific MiniLM predictions with structural OOF predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(directory, output, folds):
    structural = pd.read_csv(directory / "oof_structural.csv")
    pieces = []
    for fold in range(folds):
        file = directory / f"minilm_fold_{fold}.csv"
        manifest_file = directory / f"minilm_fold_{fold}.json"
        if not file.exists() or not manifest_file.exists():
            raise FileNotFoundError(f"Missing fresh MiniLM fold {fold}; no in-sample fallback is allowed")
        manifest = json.loads(manifest_file.read_text())
        if manifest["folds"] != folds or manifest["fold"] != fold:
            raise ValueError(f"MiniLM fold provenance mismatch: {file}")
        piece = pd.read_csv(file)
        if not (piece.fold == fold).all():
            raise ValueError(f"Incorrect fold labels: {file}")
        pieces.append(piece)
    mini = pd.concat(pieces, ignore_index=True)
    if mini.row_id.duplicated().any() or len(mini) != len(structural):
        raise ValueError("MiniLM folds do not cover every training row exactly once")
    joined = structural.merge(mini[["row_id", "headline", "fold", "p_minilm"]], on="row_id",
                              suffixes=("", "_mini"), validate="one_to_one")
    if not joined.headline.equals(joined.headline_mini) or not joined.fold.equals(joined.fold_mini):
        raise ValueError("MiniLM predictions do not align with structural folds")
    joined = joined.drop(columns=["headline_mini", "fold_mini"])
    if joined[["p_minilm", "p_tfidf", "p_stylometric"]].isna().any().any():
        raise ValueError("Missing OOF predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(output, index=False)
    print(f"Verified {len(joined)} OOF rows across {folds} folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("results/oof"))
    parser.add_argument("--output", type=Path, default=Path("results/oof/oof_all.csv"))
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    run(args.directory, args.output, args.folds)
