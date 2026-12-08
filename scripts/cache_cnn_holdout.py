"""Cache CNN probabilities on the new expansion holdout only.

The committed CNN was trained on original validation, so this script must not
be used to claim held-out validation predictions.
"""
from pathlib import Path
import pandas as pd

from model_adapters import load_torch_model, team_probabilities


frame = pd.read_csv("data/expanded_holdout_v1.csv")
probability = team_probabilities(load_torch_model(Path("submission")), frame.headline)["cnn"]
output = Path("results/final_sprint/cnn_expanded_holdout.csv")
output.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"headline": frame.headline, "label": frame.label, "p_cnn": probability}).to_csv(output, index=False)
print(output)
