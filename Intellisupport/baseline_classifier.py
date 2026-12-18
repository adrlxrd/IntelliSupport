"""
IntelliSupport - Step 1: baseline query classifier (TF-IDF + Logistic Regression)

Usage (from your project folder):
    python baseline_classifier.py --data your_data.csv
    python baseline_classifier.py --data your_data.csv --text-col query --label-col category
    python baseline_classifier.py --data tickets.csv --text-col subject,body --label-col queue --filter language=en

Outputs (in ./outputs):
    metrics.json            accuracy / precision / recall / F1  -> use in Chapter 8, Table 8.1
    classification_report.txt
    confusion_matrix.png    -> use as a figure in Chapter 8
    ../models/tfidf_lr.joblib   saved model (works offline)
"""
import argparse, json, os, sys
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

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
    sys.exit(f"Could not guess the {kind} column. Available columns: {list(cols)}\n"
             f"Run again with --{'text' if kind=='text' else 'label'}-col <name>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--text-col")
    ap.add_argument("--label-col")
    ap.add_argument("--filter", help="keep only rows where column=value, e.g. language=en")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = load(a.data)
    print(f"Loaded {a.data}: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Columns:", list(df.columns))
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

    # duplicates: identical texts in train AND test inflate the score (data leakage)
    before = len(df)
    df = df.drop_duplicates(subset=[tcol])
    if len(df) < before:
        print(f"Removed {before-len(df)} duplicate query texts (avoids train/test leakage)")

    counts = df[lcol].value_counts()
    print("\nCategory counts:\n" + counts.to_string())
    small = counts[counts < 5].index.tolist()
    if small:
        print(f"\nWARNING: dropping categories with fewer than 5 examples: {small}")
        df = df[~df[lcol].isin(small)]

    X_train, X_test, y_train, y_test = train_test_split(
        df[tcol], df[lcol], test_size=a.test_size, random_state=a.seed, stratify=df[lcol])
    print(f"\nTrain: {len(X_train)}  Test: {len(X_test)}")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    pm, rm, f1m, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    cv_n = min(5, int(counts[counts >= 5].min())) if len(counts) else 0
    cv = None
    if cv_n >= 2:
        cv = cross_val_score(model, df[tcol], df[lcol], cv=StratifiedKFold(cv_n, shuffle=True, random_state=a.seed),
                             scoring="f1_weighted").mean()

    os.makedirs("outputs", exist_ok=True); os.makedirs("models", exist_ok=True)
    metrics = {"model": "TF-IDF + Logistic Regression", "n_train": len(X_train), "n_test": len(X_test),
               "n_classes": int(df[lcol].nunique()), "accuracy": round(acc, 4),
               "precision_weighted": round(p, 4), "recall_weighted": round(r, 4), "f1_weighted": round(f1, 4),
               "f1_macro": round(f1m, 4), "cv_f1_weighted": None if cv is None else round(cv, 4)}
    json.dump(metrics, open("outputs/metrics.json", "w"), indent=2)
    rep = classification_report(y_test, pred, zero_division=0)
    open("outputs/classification_report.txt", "w").write(rep)
    print("\n" + rep)
    print(json.dumps(metrics, indent=2))

    labels = sorted(df[lcol].unique())
    fig, ax = plt.subplots(figsize=(max(5, len(labels)*0.8), max(4, len(labels)*0.7)))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=labels), display_labels=labels).plot(
        ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    ax.set_title("Confusion matrix - TF-IDF + Logistic Regression")
    fig.tight_layout(); fig.savefig("outputs/confusion_matrix.png", dpi=170); plt.close(fig)

    joblib.dump(model, "models/tfidf_lr.joblib")
    print("\nSaved: outputs/metrics.json, outputs/classification_report.txt, outputs/confusion_matrix.png, models/tfidf_lr.joblib")

    if acc > 0.97:
        print("\nNOTE: accuracy above 97% on self-created data usually means the queries are very templated/repetitive.\n"
              "That is fine for a baseline, but add more varied wording (and some tricky/overlapping queries) so the\n"
              "transformer comparison later is meaningful.")

    # quick demo with confidence (this is the idea behind the human-agent fallback)
    print("\nTry a query (empty line to quit):")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        proba = model.predict_proba([q])[0]
        i = proba.argmax()
        print(f"   category = {model.classes_[i]}   confidence = {proba[i]:.2f}")


if __name__ == "__main__":
    main()
