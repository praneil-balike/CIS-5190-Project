"""Join aligned, held-out base predictions and independent stylometric outputs."""
import argparse
import pickle
from pathlib import Path

import pandas as pd

from language_models import LM_FEATURE_NAMES


def run(base_path, style_path, model_path, output):
    base = pd.read_csv(base_path)
    style = pd.read_csv(style_path)
    if len(base) != len(style) or not base.headline.equals(style.headline) or not base.label.equals(style.label):
        raise ValueError("Base and stylometric rows must align exactly")
    with model_path.open("rb") as file:
        package = pickle.load(file)
    lm = package["lm"].transform(base.headline)
    for name in ("word_log_ratio", "char_log_ratio", "abstract_log_ratio"):
        base[name] = lm[:, LM_FEATURE_NAMES.index(name)]
    base["p_stylometric"] = style.p_nbc
    output.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("results/residual_ensemble/val_base.csv"))
    parser.add_argument("--style", type=Path, default=Path("results/stylometric/validation_predictions.csv"))
    parser.add_argument("--model", type=Path, default=Path("results/stylometric/model.pkl"))
    parser.add_argument("--output", type=Path, default=Path("results/residual_ensemble/val_meta.csv"))
    args = parser.parse_args()
    run(args.base, args.style, args.model, args.output)
