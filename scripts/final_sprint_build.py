"""Build three grader-ready, self-contained submissions from selected models."""
import hashlib
import json
import shutil
from pathlib import Path

import torch


ROOT = Path("submission/final_candidates")
BASE = Path("submission/minilm_l12_full_submission4")
PAYLOAD = Path("results/final_sprint/style38k_payload.bin")
PARAMETERS = Path("results/final_sprint/selected_parameters.json")

WRAPPER = '''

_BaseModel = Model

class Model(_BaseModel):
    def __init__(self):
        super().__init__()
        self.register_buffer("portable_payload", torch.zeros(PAYLOAD_SIZE, dtype=torch.uint8))
        self._portable_cache = None

    def _payload(self):
        if self._portable_cache is None:
            self._portable_cache = pickle.loads(zlib.decompress(self.portable_payload.cpu().numpy().tobytes()))
        return self._portable_cache

    def _style_proba(self, texts):
        payload = self._payload()
        out = []
        for headline in texts:
            features = {**extract(headline), **lm_features(headline, payload["lms"], tokens, abstract_tokens)}
            vector = [float(np.float32(features[name])) for name in payload["style_features"]]
            margin = tree_margin(vector, payload["style_trees"], portable_logit(payload["style_base_score"]))
            out.append(portable_sigmoid(margin))
        return np.asarray(out)

    def predict_proba(self, texts):
        texts = [str(text) for text in texts]
        if not texts:
            return np.empty(0, dtype=float)
        mini = self.bert_proba(texts)
        style = self._style_proba(texts)
        if METHOD == "blend":
            return 0.5 * (mini + style)
        tfidf = self.tfidf_proba(texts)
        z = (STACK_INTERCEPT + STACK_COEF[0] * np.asarray([portable_logit(p) for p in mini])
             + STACK_COEF[1] * np.asarray([portable_logit(p) for p in tfidf])
             + STACK_COEF[2] * np.asarray([portable_logit(p) for p in style]))
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    def predict(self, texts):
        return [LABELS[int(p >= 0.5)] for p in self.predict_proba(texts)]


def get_model():
    return Model()
'''


def run():
    payload = PAYLOAD.read_bytes()
    params = json.loads(PARAMETERS.read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    base_source = (BASE / "model.py").read_text()
    style_source = Path("scripts/stylometric_features.py").read_text()
    runtime_source = Path("scripts/portable_runtime.py").read_text()
    base_state = torch.load(BASE / "model.pt", map_location="cpu", weights_only=True)
    if "state_dict" in base_state:
        base_state = base_state["state_dict"]
    manifest = {"base_checkpoint_sha256": hashlib.sha256((BASE / "model.pt").read_bytes()).hexdigest(),
                "style_payload_sha256": hashlib.sha256(payload).hexdigest(),
                "stack": params, "candidates": {}}
    for number, method in (("01", "baseline"), ("02", "blend"), ("03", "stack")):
        folder = ROOT / number
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BASE / "preprocess.py", folder / "preprocess.py")
        if method == "baseline":
            shutil.copyfile(BASE / "model.py", folder / "model.py")
            shutil.copyfile(BASE / "model.pt", folder / "model.pt")
        else:
            config = (f"\nPAYLOAD_SIZE = {len(payload)}\nMETHOD = {method!r}\n"
                      f"STACK_COEF = {params['stack_coef']!r}\n"
                      f"STACK_INTERCEPT = {params['stack_intercept']!r}\n")
            (folder / "model.py").write_text(base_source + "\n\n" + style_source + "\n\n" + runtime_source + config + WRAPPER)
            state = dict(base_state)
            state["portable_payload"] = torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone()
            torch.save(state, folder / "model.pt")
        assert {p.name for p in folder.iterdir()} == {"model.py", "model.pt", "preprocess.py"}
        manifest["candidates"][number] = {"method": method,
            "model_pt_sha256": hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest(),
            "model_pt_bytes": (folder / "model.pt").stat().st_size}
    Path("results/final_sprint/package_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["candidates"], indent=2))


if __name__ == "__main__":
    run()
