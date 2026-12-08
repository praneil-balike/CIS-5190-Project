"""Check the exported submission probabilities against cached selection data."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load(folder):
    spec = importlib.util.spec_from_file_location("candidate_" + folder.name, folder / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.get_model()
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model


def run():
    frame = pd.read_csv("results/final_sprint/selected_probability_reference.csv").head(100)
    references = {"01": "xue_full_50_50", "02": "mini_style38k_50_50",
                  "03": "l2_stack_full_style38k"}
    report = {}
    for number, column in references.items():
        folder = Path("submission/final_candidates") / number
        model = load(folder)
        values = model.predict_proba(frame.headline.tolist())
        difference = np.abs(values - frame[column].to_numpy())
        maximum = float(difference.max())
        assert maximum < 1e-5, (number, maximum)
        report[number] = {"rows": len(frame), "max_probability_error": maximum,
                          "labels_match": bool(np.all((values >= 0.5) == (frame[column] >= 0.5)))}
        del model
    Path("results/final_sprint/package_equivalence.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
