"""Fine-tune a fresh pretrained MiniLM on one outer fold, then predict its holdout.

Requires original all-MiniLM-L12-v2 pretrained weights and vocab from the team
notebook. A checkpoint previously fine-tuned on any evaluation row is refused
as initialization by design. Run once per fold; outputs are resumable CSVs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from model_adapters import load_module


class Headlines(Dataset):
    def __init__(self, texts, labels):
        self.texts, self.labels = texts, labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], int(self.labels[index])


def load_pretrained(model, path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    clean = {}
    for key, value in state.items():
        for prefix in ("bert.", "0.auto_model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        key = key.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias")
        clean[key] = value
    target = model.bert.state_dict()
    loaded = {key: value for key, value in clean.items() if key in target and value.shape == target[key].shape}
    missing = set(target) - set(loaded)
    if missing:
        raise ValueError(f"Pretrained MiniLM missing required tensors: {sorted(missing)[:5]}")
    model.bert.load_state_dict(loaded, strict=True)


def run(args):
    if "submission" in str(args.pretrained_weights).lower() or "results" in str(args.pretrained_weights).lower():
        raise ValueError("Use original pretrained MiniLM weights, not a team fine-tuned checkpoint")
    frame = pd.read_csv(args.train).fillna({"headline": ""})
    if args.max_rows:
        frame = frame.groupby("label", group_keys=False).sample(n=args.max_rows // 2, random_state=args.seed)
    frame = frame.reset_index(drop=True)
    y = (frame.label == "NBC").astype(int).to_numpy()
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(np.zeros(len(y)), y))
    fit, held = fold_indices[args.fold]
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / f"minilm_fold_{args.fold}.csv"
    if destination.exists():
        cached = pd.read_csv(destination)
        if cached.row_id.tolist() != held.tolist():
            raise ValueError("Existing fold cache has different row indices")
        print("Fold already completed:", destination)
        return
    torch.manual_seed(args.seed + args.fold)
    module = load_module(Path("submission/minilm_l12_submission3/model.py"))
    model = module.get_model()
    load_pretrained(model, args.pretrained_weights)
    model.set_vocab(args.vocab.read_text(encoding="utf-8"))
    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else (
        "cpu" if args.device == "auto" else args.device)
    model.to(device)
    def collate(batch):
        texts, labels = zip(*batch)
        ids, mask = model.encode(list(texts))
        return ids, mask, torch.tensor(labels)
    loader = DataLoader(Headlines(frame.headline.iloc[fit].tolist(), y[fit]),
                        batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(loader)
    warmup = max(1, int(total_steps * 0.06))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:
        step / warmup if step < warmup else max(0.0, (total_steps - step) / max(1, total_steps-warmup)))
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for ids, mask, labels in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(ids.to(device), mask.to(device)), labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.detach().item()
        print(f"fold {args.fold} epoch {epoch+1}: loss {running / len(loader):.4f}", flush=True)
    held_text = frame.headline.iloc[held].tolist()
    p = model.bert_proba(held_text, batch_size=args.batch_size)
    pd.DataFrame({"row_id": held, "headline": held_text, "fold": args.fold, "p_minilm": p}).to_csv(destination, index=False)
    manifest = {"fold": args.fold, "folds": args.folds, "seed": args.seed, "epochs": args.epochs,
                "pretrained_sha256": hashlib.sha256(args.pretrained_weights.read_bytes()).hexdigest(),
                "train_rows": len(fit), "held_rows": len(held), "device": device}
    (args.output / f"minilm_fold_{args.fold}.json").write_text(json.dumps(manifest, indent=2))
    if args.save_checkpoint:
        torch.save(model.state_dict(), args.output / f"minilm_fold_{args.fold}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--pretrained-weights", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/oof"))
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--save-checkpoint", action="store_true")
    run(parser.parse_args())
