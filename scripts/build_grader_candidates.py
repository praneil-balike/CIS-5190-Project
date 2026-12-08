"""Build four separate three-file grader submissions from validated artifacts.

Selection is based on saved validation results; no local-test threshold search
occurs here. Each candidate subdirectory contains only submission files.
"""
import argparse
import pickle
import shutil
import subprocess
import sys
from pathlib import Path


LOGISTIC_OVERRIDE = '''

# Candidate: L2 logistic stack of MiniLM, TF-IDF and independent stylometry.
_CandidateBase = Model
class Model(_CandidateBase):
    def predict_proba(self, texts):
        texts = [str(t) for t in texts]
        if not texts:
            return np.empty(0, dtype=float)
        mini = self.bert_proba(texts)
        tfidf = self.tfidf_proba(texts)
        payload = self._payload()
        style = [portable_predict_one(t, a, b, payload, extract, tokens, abstract_tokens)[1]
                 for t, a, b in zip(texts, mini, tfidf)]
        return np.asarray([portable_sigmoid(LOGISTIC_INTERCEPT + sum(
            c * portable_logit(p) for c, p in zip(LOGISTIC_COEF, (a, b, s))))
            for a, b, s in zip(mini, tfidf, style)])

    def predict(self, texts):
        return [LABELS[int(p >= 0.5)] for p in self.predict_proba(texts)]

def get_model():
    return Model()
'''


BLEND_OVERRIDE = '''

# Candidate: fixed 60% team baseline and 40% expanded-data stylometry.
_CandidateBase = Model
class Model(_CandidateBase):
    def predict_proba(self, texts):
        texts = [str(t) for t in texts]
        if not texts:
            return np.empty(0, dtype=float)
        mini = self.bert_proba(texts)
        tfidf = self.tfidf_proba(texts)
        payload = self._payload()
        style = [portable_predict_one(t, a, b, payload, extract, tokens, abstract_tokens)[1]
                 for t, a, b in zip(texts, mini, tfidf)]
        return np.asarray([0.6 * (0.5 * a + 0.5 * b) + 0.4 * s
                           for a, b, s in zip(mini, tfidf, style)])

    def predict(self, texts):
        return [LABELS[int(p >= 0.5)] for p in self.predict_proba(texts)]

def get_model():
    return Model()
'''


FILES = ("model.py", "preprocess.py", "model.pt")


def copy_three(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        shutil.copyfile(source / name, destination / name)


def build(output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Candidate folder already contains files: {output}")
    output.mkdir(parents=True, exist_ok=True)
    original = Path("submission/residual_ensemble")
    copy_three(original, output / "01_residual_20k")

    with Path("results/residual_ensemble/calibration_models.pkl").open("rb") as file:
        logistic = pickle.load(file)["logistic"]
    if logistic.coef_.shape != (1, 3):
        raise ValueError("Expected three-model logistic stack")
    linear = output / "02_logistic_stack_20k"
    copy_three(original, linear)
    coefficients = [float(v) for v in logistic.coef_[0]]
    intercept = float(logistic.intercept_[0])
    with (linear / "model.py").open("a") as file:
        file.write(f"\nLOGISTIC_COEF = {coefficients!r}\nLOGISTIC_INTERCEPT = {intercept!r}\n")
        file.write(LOGISTIC_OVERRIDE)

    expanded = output / "03_residual_40k_weighted"
    subprocess.run([sys.executable, "scripts/build_submission.py", "--payload",
                    "results/residual_ensemble_40k/portable_payload.bin", "--output",
                    str(expanded), "--submission-only"], check=True)
    blend = output / "04_static_blend_40k_weighted"
    copy_three(expanded, blend)
    with (blend / "model.py").open("a") as file:
        file.write(BLEND_OVERRIDE)

    for directory in sorted(output.iterdir()):
        if directory.is_dir() and set(p.name for p in directory.iterdir()) != set(FILES):
            raise RuntimeError(f"Submission folder contains extra or missing files: {directory}")
    print("Built:")
    for directory in sorted(output.iterdir()):
        print(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("submission/grader_candidates"))
    args = parser.parse_args()
    build(args.output)
