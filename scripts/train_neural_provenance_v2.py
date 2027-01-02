"""Fine-tune a compact 4-class Neural Provenance Parser (~280M mDeBERTa-v3-base) for v2.0.

Classes:
  0 = none
  1 = derived_from
  2 = invalidates
  3 = partially_updates

Trains on `data/neural_v20_train/train_4class.jsonl` (100% disjoint from N=80 held-out test),
evaluates macro-F1 + `none` precision (false-positive rate on corporate distractors & controls!)
on `data/neural_v20_train/val_4class.jsonl`, and saves the best checkpoint to
`models/neural_provenance_v20/`.

Designed to run in ~3 minutes on a single free Kaggle T4 GPU (0 EUR).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
ID2LABEL = {0: "none", 1: "derived_from", 2: "invalidates", 3: "partially_updates"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


class EdgeDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_len: int = 256) -> None:
        self.rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        enc = self.tokenizer(
            r["new_text"],
            r["old_text"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(r["label_id"], dtype=torch.long),
        }


def evaluate(model, loader, device: str) -> dict:
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            golds.extend(batch["labels"].tolist())

    f1s = []
    per_class = {}
    for cid, cname in ID2LABEL.items():
        tp = sum(1 for p, g in zip(preds, golds) if p == cid and g == cid)
        fp = sum(1 for p, g in zip(preds, golds) if p == cid and g != cid)
        fn = sum(1 for p, g in zip(preds, golds) if p != cid and g == cid)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[cname] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1s.append(f1)

    # Critical safety metric: false-positive edge rate on true `none` pairs (distractors & controls)
    none_total = sum(1 for g in golds if g == 0)
    none_fp = sum(1 for p, g in zip(preds, golds) if g == 0 and p != 0)
    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "none_false_positive_rate": round(none_fp / none_total, 4) if none_total else 0.0,
        "per_class": per_class,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "neural_provenance_v20")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    train_ds = EdgeDataset(ROOT / "data" / "neural_v20_train" / "train_4class.jsonl", tokenizer)
    val_ds = EdgeDataset(ROOT / "data" / "neural_v20_train" / "val_4class.jsonl", tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=4,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    ).to(device)

    # Mild class weights to balance rare `partially_updates` without inflating `none` false positives
    counts = Counter(r["label_id"] for r in train_ds.rows)
    total = sum(counts.values())
    weights = torch.tensor([total / (4.0 * max(counts[i], 1)) for i in range(4)], dtype=torch.float32, device=device)
    # Keep `none` weight >= 1.2 so hard corporate negatives stay strongly penalized
    weights[0] = max(weights[0].item(), 1.2)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1 = -1.0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            loss = loss_fn(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += loss.item()
        metrics = evaluate(model, val_loader, device)
        print(
            f"[Epoch {epoch}/{args.epochs}] loss={tot_loss/len(train_loader):.4f} | "
            f"val_macro_f1={metrics['macro_f1']:.4f} | none_FP={metrics['none_false_positive_rate']*100:.2f}% | "
            f"{metrics['per_class']}",
            flush=True,
        )
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            (args.out_dir / "val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nBest val macro-F1 = {best_f1:.4f} saved to {args.out_dir}")


if __name__ == "__main__":
    main()
