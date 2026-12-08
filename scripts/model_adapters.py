"""Adapters for team checkpoints. Every probability is P(NBC)."""
import importlib.util
from pathlib import Path

import numpy as np


def load_module(path):
    spec = importlib.util.spec_from_file_location("team_model_" + path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_torch_model(directory):
    import torch
    directory = Path(directory)
    module = load_module(directory / "model.py")
    model = module.get_model()
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=True)
    model.eval()
    return model


def team_probabilities(model, texts, batch_size=32):
    texts = list(texts)
    output = {}
    if hasattr(model, "bert_proba"):
        output["minilm"] = np.concatenate([model.bert_proba(texts[i:i+batch_size])
                                            for i in range(0, len(texts), batch_size)])
        output["tfidf"] = np.asarray(model.tfidf_proba(texts), dtype=float)
    else:
        import torch
        with torch.no_grad():
            output["cnn"] = np.concatenate([model.predict_proba(texts[i:i+batch_size])[:, 1].numpy()
                                            for i in range(0, len(texts), batch_size)])
    if any(v.shape != (len(texts),) or not np.isfinite(v).all() or (v < 0).any() or (v > 1).any()
           for v in output.values()):
        raise ValueError("Invalid model probabilities")
    return output


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))
