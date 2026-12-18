"""
IntelliSupport - Step 2: fine-tune a pretrained transformer (DistilBERT) for query classification.

Uses the SAME cleaning and the SAME train/test split as baseline_classifier.py, so the
numbers are directly comparable (baseline vs transformer) in Chapter 8.

Usage:
    python finetune_transformer.py --data ..\\dataset-tickets-multi-lang-4-20k.csv ^
        --text-col subject,body --label-col queue --filter language=en

Multilingual data (all languages, no --filter):
    python finetune_transformer.py ... --model distilbert-base-multilingual-cased

Outputs (never overwrites the baseline files):
    outputs/metrics_<tag>.json, outputs/classification_report_<tag>.txt, outputs/confusion_matrix_<tag>.png
    models/<tag>/   (saved model + tokenizer -> loads OFFLINE)
"""
import argparse, json, os, sys, time, random
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

TEXT_GUESSES = ["body", "text", "query", "message", "question", "utterance", "customer_query", "description"]
LABEL_GUESSES = ["queue", "category", "label", "intent", "class", "topic", "department"]


def load(path):
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def guess(cols, options, given, kind):
    if given:
        names = [g.strip() for g in given.split(",")] if kind == "text" else [given]
        for g in names:
            if g not in cols:
                sys.exit(f"Column '{g}' not found. Available columns: {list(cols)}")
        return names if kind == "text" else given
    lower = {c.lower(): c for c in cols}
    for o in options:
        if o in lower:
            return [lower[o]] if kind == "text" else lower[o]
    sys.exit(f"Could not guess the {kind} column. Available columns: {list(cols)}")


def prepare(a):
    """Identical to baseline_classifier.py so the split is the same."""
    df = load(a.data)
    print(f"Loaded {a.data}: {df.shape[0]} rows x {df.shape[1]} columns")
    if a.filter:
        fc, fv = a.filter.split("=", 1)
        if fc not in df.columns:
            sys.exit(f"Filter column '{fc}' not found. Available columns: {list(df.columns)}")
        df = df[df[fc].astype(str) == fv]
        print(f"Filter {fc}={fv}: {len(df)} rows kept")
    tcols = guess(df.columns, TEXT_GUESSES, a.text_col, "text")
    lcol = guess(df.columns, LABEL_GUESSES, a.label_col, "label")
    print(f"Using text column(s) = {tcols}, label column = '{lcol}'")
    tcol = "__text__"
    df = df[tcols + [lcol]].dropna(subset=[lcol])
    df[tcol] = df[tcols].fillna("").astype(str).agg(" ".join, axis=1)
    df = df[[tcol, lcol]]
    df[tcol] = df[tcol].astype(str).str.strip()
    df[lcol] = df[lcol].astype(str).str.strip()
    df = df[df[tcol] != ""]
    before = len(df)
    df = df.drop_duplicates(subset=[tcol])
    if len(df) < before:
        print(f"Removed {before-len(df)} duplicate query texts")
    counts = df[lcol].value_counts()
    small = counts[counts < 5].index.tolist()
    if small:
        print(f"Dropping categories with fewer than 5 examples: {small}")
        df = df[~df[lcol].isin(small)]
    X_train, X_test, y_train, y_test = train_test_split(
        df[tcol], df[lcol], test_size=a.test_size, random_state=a.seed, stratify=df[lcol])
    return X_train.tolist(), X_test.tolist(), y_train.tolist(), y_test.tolist(), sorted(df[lcol].unique())


def batches(enc, labels, idx, bs, tok):
    for i in range(0, len(idx), bs):
        sel = idx[i:i + bs]
        feats = [{k: enc[k][j] for k in enc.keys()} for j in sel]
        b = tok.pad(feats, return_tensors="pt")
        b["labels"] = torch.tensor([labels[j] for j in sel])
        yield b


@torch.no_grad()
def predict(model, tok, texts, dev, max_len, bs=64):
    model.eval()
    enc = tok(texts, truncation=True, max_length=max_len)
    out = []
    for i in range(0, len(texts), bs):
        feats = [{k: enc[k][j] for k in enc.keys()} for j in range(i, min(i + bs, len(texts)))]
        b = {k: v.to(dev) for k, v in tok.pad(feats, return_tensors="pt").items()}
        out.append(torch.softmax(model(**b).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--text-col"); ap.add_argument("--label-col")
    ap.add_argument("--filter", help="e.g. language=en")
    ap.add_argument("--model", default="distilbert-base-uncased",
                    help="HF model name or a local folder. For several languages use distilbert-base-multilingual-cased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", help="name for output files (default: derived from model + label)")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    X_train, X_test, y_train, y_test, labels = prepare(a)
    l2i = {l: i for i, l in enumerate(labels)}
    ytr = [l2i[y] for y in y_train]; yte = [l2i[y] for y in y_test]
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  Classes: {len(labels)}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("WARNING: no GPU found - training on CPU will be slow (try fewer epochs or a smaller --max-len).")
    use_amp = dev.type == "cuda"

    tag = a.tag or (os.path.basename(a.model.rstrip("/\\")).replace("/", "_") + "_" + (a.label_col or "label"))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(labels), id2label={i: l for i, l in enumerate(labels)}, label2id=l2i,
        ignore_mismatched_sizes=True).to(dev)

    enc = tok(X_train, truncation=True, max_length=a.max_len)
    steps = a.epochs * ((len(X_train) + a.batch_size - 1) // a.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time(); step = 0
    for ep in range(1, a.epochs + 1):
        model.train(); idx = list(range(len(X_train))); random.shuffle(idx); tot = 0.0; n = 0
        for b in batches(enc, ytr, idx, a.batch_size, tok):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**b).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item(); n += 1; step += 1
            if step % 50 == 0:
                print(f"  epoch {ep}/{a.epochs}  step {step}/{steps}  loss {tot/n:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        print(f"Epoch {ep} done - average training loss {tot/n:.4f}  ({time.time()-t0:.0f}s)")

    proba = predict(model, tok, X_test, dev, a.max_len)
    pred = proba.argmax(1)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
    pm, rm, f1m, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    os.makedirs("outputs", exist_ok=True); os.makedirs("models", exist_ok=True)
    metrics = {"model": a.model, "n_train": len(X_train), "n_test": len(X_test), "n_classes": len(labels),
               "epochs": a.epochs, "batch_size": a.batch_size, "max_len": a.max_len, "lr": a.lr,
               "accuracy": round(acc, 4), "precision_weighted": round(p, 4), "recall_weighted": round(r, 4),
               "f1_weighted": round(f1, 4), "f1_macro": round(f1m, 4), "train_seconds": round(time.time() - t0)}
    json.dump(metrics, open(f"outputs/metrics_{tag}.json", "w"), indent=2)
    rep = classification_report(yte, pred, target_names=labels, zero_division=0)
    open(f"outputs/classification_report_{tag}.txt", "w", encoding="utf-8").write(rep)
    print("\n" + rep); print(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 0.8), max(4, len(labels) * 0.7)))
    ConfusionMatrixDisplay(confusion_matrix(yte, pred, labels=range(len(labels))), display_labels=labels).plot(
        ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix - {os.path.basename(a.model.rstrip('/\\\\'))}")
    fig.tight_layout(); fig.savefig(f"outputs/confusion_matrix_{tag}.png", dpi=170); plt.close(fig)

    save_dir = os.path.join("models", tag)
    model.save_pretrained(save_dir); tok.save_pretrained(save_dir)
    json.dump(labels, open(os.path.join(save_dir, "labels.json"), "w"), ensure_ascii=False)
    print(f"\nSaved model to {save_dir}  (loads offline: --model {save_dir})")

    print("\nTry a query (empty line to quit):")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        pr = predict(model, tok, [q], dev, a.max_len)[0]; i = int(pr.argmax())
        print(f"   category = {labels[i]}   confidence = {pr[i]:.2f}")


if __name__ == "__main__":
    main()
