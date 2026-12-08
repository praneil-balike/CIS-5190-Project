"""Run the submitted three-model stack on headlines or URL slugs from the CLI.

Examples:
    .venv/bin/python scripts/demo_final_model.py --demo
    .venv/bin/python scripts/demo_final_model.py --text "winter storm delivers snow and ice across the southeast"
    .venv/bin/python scripts/demo_final_model.py
"""
import argparse
import importlib.util
import re
from pathlib import Path

import torch


MODEL_DIR = Path(__file__).resolve().parents[1] / "submission" / "final_candidates" / "03"
DEMO_SAMPLES = [
    ("bernie sanders clashes town hall attendee over schumer leadership during shutdown", "FoxNews"),
    ("lions sack lamar jackson times while rushing yards win over ravens", "FoxNews"),
    ("brooke burke flaunts beach body during malibu yoga session", "FoxNews"),
    ("nordstrom go private billion deal founding family", "NBC"),
    ("winter storm delivers snow and ice across the southeast", "NBC"),
    ("fans around the world mourn the death of liam payne", "NBC"),
]


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_model():
    torch.set_num_threads(2)
    package = import_file("final_submission_model", MODEL_DIR / "model.py")
    model = package.get_model()
    state = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def model_input(raw, preprocess):
    raw = raw.strip()
    if raw.startswith(("http://", "https://", "/")):
        return preprocess.to_headline(raw)
    # Plain text has no URL metadata; match the grader's lowercase word input.
    return " ".join(word for word in re.findall(r"[a-z0-9]+", raw.lower())
                    if not any(char.isdigit() for char in word))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Show six labeled holdout examples")
    parser.add_argument("--text", help="Classify one headline or URL slug and exit")
    args = parser.parse_args()
    preprocess = import_file("final_submission_preprocess", MODEL_DIR / "preprocess.py")
    model = load_model()

    if args.demo:
        inputs = [model_input(text, preprocess) for text, _ in DEMO_SAMPLES]
        with torch.no_grad():
            labels = model.predict(inputs)
        for (text, expected), label in zip(DEMO_SAMPLES, labels):
            print(f"{label:7}  expected={expected:7}  {text}")
        return

    if args.text is not None:
        with torch.no_grad():
            print(model.predict([model_input(args.text, preprocess)])[0])
        return

    print("Enter a headline or URL slug. Ctrl-D or 'quit' exits.")
    try:
        while True:
            raw = input("headline> ").strip()
            if raw.lower() in {"quit", "exit"}:
                break
            if raw:
                with torch.no_grad():
                    print(model.predict([model_input(raw, preprocess)])[0])
    except EOFError:
        print()


if __name__ == "__main__":
    main()
