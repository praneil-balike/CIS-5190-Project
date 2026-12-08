"""Build a three-file, XGBoost-free residual submission from verified payload."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


SUBCLASS = '''

# Portable residual wrapper. The base class above is the team's original model.
_BaseModel = Model

class Model(_BaseModel):
    def __init__(self):
        super().__init__()
        self.register_buffer("portable_payload", torch.zeros(PAYLOAD_SIZE, dtype=torch.uint8))
        self._portable_cache = None

    def _payload(self):
        if self._portable_cache is None:
            blob = self.portable_payload.cpu().numpy().tobytes()
            self._portable_cache = pickle.loads(zlib.decompress(blob))
        return self._portable_cache

    def predict_proba(self, texts):
        texts = [str(text) for text in texts]
        if not texts:
            return np.empty(0, dtype=float)
        mini = self.bert_proba(texts)
        tfidf = self.tfidf_proba(texts)
        payload = self._payload()
        return np.asarray([portable_predict_one(text, p_mini, p_tfidf, payload,
                           extract, tokens, abstract_tokens)[0]
                           for text, p_mini, p_tfidf in zip(texts, mini, tfidf)])

    def predict(self, texts):
        return [LABELS[int(p >= 0.5)] for p in self.predict_proba(texts)]


def get_model():
    return Model()
'''


def run(payload_path, output, submission_only=False):
    base = Path("submission/minilm_l12_submission3")
    payload = payload_path.read_bytes()
    output.mkdir(parents=True, exist_ok=True)
    source = (base / "model.py").read_text()
    style = Path("scripts/stylometric_features.py").read_text()
    portable = Path("scripts/portable_runtime.py").read_text()
    (output / "model.py").write_text(source + "\n\n" + style + "\n\n" + portable +
        f"\nPAYLOAD_SIZE = {len(payload)}\n" + SUBCLASS)
    shutil.copyfile(base / "preprocess.py", output / "preprocess.py")
    state = torch.load(base / "model.pt", map_location="cpu", weights_only=False)
    if "state_dict" in state:
        state = state["state_dict"]
    state["portable_payload"] = torch.tensor(list(payload), dtype=torch.uint8)
    torch.save(state, output / "model.pt")
    if not submission_only:
        (output / "build_manifest.json").write_text(json.dumps({
            "base_checkpoint_sha256": hashlib.sha256((base / "model.pt").read_bytes()).hexdigest(),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "payload_bytes": len(payload), "checkpoint_bytes": (output / "model.pt").stat().st_size,
            "dependencies_at_inference": ["torch", "numpy", "scipy", "scikit-learn"],
            "xgboost_needed_at_inference": False}, indent=2))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, default=Path("results/residual_ensemble/portable_payload.bin"))
    parser.add_argument("--output", type=Path, default=Path("submission/residual_ensemble"))
    parser.add_argument("--submission-only", action="store_true",
                        help="Write exactly model.py, preprocess.py, and model.pt")
    args = parser.parse_args()
    run(args.payload, args.output, args.submission_only)
