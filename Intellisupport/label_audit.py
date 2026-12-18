"""
IntelliSupport - label-quality audit of a support-ticket dataset (for the paper)

Question: are the labels (type, priority, queue) consistent and predictable from the ticket text?
CPU only. Needs: pandas, numpy, scikit-learn, matplotlib (all already installed).

Step 1 - run the audit:
    python label_audit.py --data "dataset-tickets-multi-lang-4-20k.csv" --filter language=en

Step 2 - (optional, strongest evidence) label a blind sample by hand:
    open  audit_outputs/review_<label>.csv  in Excel, fill the empty column  human_label
    (use only the label names listed in the file's last column header row note, see README printed at the end),
    save, then:
    python label_audit.py --score-review audit_outputs/review_priority.csv

Outputs (folder audit_outputs/): audit_results.json, review_<label>.csv (blind), review_key_<label>.csv (hidden key),
flagged_<label>.csv (suspected label issues), plots.
"""
import argparse, json, os, sys, re
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data")
ap.add_argument("--filter", help="e.g. language=en")
ap.add_argument("--text-col", default="subject,body")
ap.add_argument("--labels", default="type,priority,queue")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="audit_outputs")
ap.add_argument("--review-flagged", type=int, default=60, help="flagged tickets per label in the blind review file")
ap.add_argument("--review-control", type=int, default=40, help="unflagged control tickets per label")
ap.add_argument("--score-review", help="path to a filled review_<label>.csv")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip().lower()


# --------------------------------------------------------------------------- scoring of a filled review file
if a.score_review:
    lab = os.path.basename(a.score_review).replace("review_", "").replace(".csv", "")
    key = pd.read_csv(os.path.join(os.path.dirname(a.score_review) or ".", f"review_key_{lab}.csv"))
    rv = pd.read_csv(a.score_review)
    m = rv.merge(key, on="id")
    m = m[m["human_label"].astype(str).str.strip().ne("") & m["human_label"].notna()].copy()
    m["human_label"] = m["human_label"].astype(str).str.strip().str.lower()
    for c in ("label_given", "model_suggestion"):
        m[c] = m[c].astype(str).str.strip().str.lower()
    out = {"label": lab, "n_labelled": int(len(m))}
    for grp in ("flagged", "control"):
        g = m[m["group"] == grp]
        if len(g):
            out[grp] = {"n": int(len(g)),
                        "human_agrees_with_given_label": float((g["human_label"] == g["label_given"]).mean()),
                        "human_agrees_with_model_suggestion": float((g["human_label"] == g["model_suggestion"]).mean())}
    print(json.dumps(out, indent=2))
    json.dump(out, open(os.path.join(a.out, f"review_score_{lab}.json"), "w"), indent=2)
    print("\nReading it: if humans agree with the given label much less often in the flagged group than in the control group,\n"
          "the detector really finds label problems. If humans agree with the model's suggestion, the dataset label is likely wrong.")
    sys.exit(0)

if not a.data:
    sys.exit("Please pass --data")

# --------------------------------------------------------------------------- load
try:
    df = pd.read_csv(a.data)
except UnicodeDecodeError:
    df = pd.read_csv(a.data, encoding="latin-1")
print(f"Loaded {len(df)} rows; columns: {list(df.columns)}")
if a.filter:
    fc, fv = a.filter.split("=", 1)
    df = df[df[fc].astype(str) == fv]
    print(f"Filter {fc}={fv}: {len(df)} rows")
tcols = [c.strip() for c in a.text_col.split(",")]
df = df.copy()
df["__text__"] = df[tcols].fillna("").astype(str).agg(" ".join, axis=1).map(lambda s: s.strip())
df = df[df["__text__"] != ""]
labels = [l.strip() for l in a.labels.split(",") if l.strip() in df.columns]
missing = [l for l in a.labels.split(",") if l.strip() not in df.columns]
if missing:
    print("Skipping label columns that are not in the file:", missing)
for l in labels:
    df[l] = df[l].astype(str).str.strip()

res = {"n_rows_after_filter": int(len(df)), "labels": {}}

# --------------------------------------------------------------------------- 1. exact duplicate texts with conflicting labels
df["__key__"] = df["__text__"].map(norm)
grp = df.groupby("__key__")
n_groups_dup = int((grp.size() > 1).sum())
res["exact_duplicates"] = {"texts_appearing_more_than_once": n_groups_dup,
                           "rows_in_those_texts": int(grp.size()[grp.size() > 1].sum())}
for l in labels:
    conflict = int((grp[l].nunique() > 1).sum())
    both = int(((grp.size() > 1) & (grp[l].nunique() > 1)).sum())
    res["labels"].setdefault(l, {})["exact_dup_conflicts"] = {"texts_with_conflicting_labels": both,
        "share_of_duplicated_texts": (both / n_groups_dup if n_groups_dup else None)}
    print(f"[{l}] exact duplicate texts: {n_groups_dup}; with conflicting labels: {both}")

df = df.drop_duplicates(subset="__key__").reset_index(drop=True)
df["id"] = np.arange(len(df))
print(f"\nAfter removing duplicate texts: {len(df)} unique tickets")
res["n_unique_tickets"] = int(len(df))

# --------------------------------------------------------------------------- 2. near-duplicate disagreement
vec_nd = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
X = vec_nd.fit_transform(df["__text__"]).astype(np.float32).tocsr()
n = X.shape[0]
thr = [0.80, 0.90, 0.95]
pair_counts = {t: 0 for t in thr}
disagree = {l: {t: 0 for t in thr} for l in labels}
vals = {l: df[l].to_numpy() for l in labels}
CH = 1000
for s in range(0, n, CH):
    S = (X[s:s + CH] @ X.T).toarray()
    for r in range(S.shape[0]):
        S[r, : s + r + 1] = 0  # keep each pair once (j > i)
    ii, jj = np.where(S >= thr[0])
    sims = S[ii, jj]
    for i, j, sv in zip(ii + s, jj, sims):
        for t in thr:
            if sv >= t:
                pair_counts[t] += 1
                for l in labels:
                    if vals[l][i] != vals[l][j]:
                        disagree[l][t] += 1
res["near_duplicates"] = {"pairs": {str(t): int(pair_counts[t]) for t in thr}}
for l in labels:
    res["labels"].setdefault(l, {})["near_dup_disagreement"] = {
        str(t): (disagree[l][t] / pair_counts[t] if pair_counts[t] else None) for t in thr}
    print(f"[{l}] share of near-duplicate pairs (cosine>=0.90) with different labels: "
          f"{(disagree[l][0.90] / pair_counts[0.90]) if pair_counts[0.90] else float('nan'):.3f}  (pairs: {pair_counts[0.90]})")

# --------------------------------------------------------------------------- 3. out-of-fold predictions + confident learning
cv = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
rng = np.random.default_rng(a.seed)
for l in labels:
    print(f"\n=== {l} ===")
    classes = sorted(df[l].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    y = df[l].map(cidx).to_numpy()
    if np.bincount(y).min() < a.folds:
        print("  skipped: a class has fewer examples than folds"); continue
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
                     ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    P = cross_val_predict(pipe, df["__text__"], y, cv=cv, method="predict_proba")
    oof_acc = float((P.argmax(1) == y).mean())
    maj = float(np.bincount(y).max() / len(y))
    # confident joint
    t = np.array([P[y == j, j].mean() for j in range(len(classes))])
    K = len(classes)
    C = np.zeros((K, K), dtype=int); sug = np.full(len(y), -1); counted = 0
    for i in range(len(y)):
        cand = [j for j in range(K) if P[i, j] >= t[j]]
        if not cand:
            continue
        j = max(cand, key=lambda k: P[i, k]); C[y[i], j] += 1; sug[i] = j; counted += 1
    off = int(C.sum() - np.trace(C))
    noise_est = off / counted if counted else None
    flagged = np.where((sug >= 0) & (sug != y))[0]
    margin = P[flagged, sug[flagged]] - P[flagged, y[flagged]]
    order = flagged[np.argsort(-margin)]
    print(f"  out-of-fold accuracy {oof_acc:.3f} (majority class {maj:.3f})")
    print(f"  confident-learning estimate of label issues: {noise_est:.3f}  ({len(flagged)} flagged of {len(y)})")
    unpredictable = oof_acc < maj + 0.05
    if unpredictable:
        print("  NOTE: accuracy is within 5 points of always guessing the biggest class, so these labels look almost unrelated to the text.\n"
              "        The issue-rate estimate is not reliable here; the finding itself is that the label is not predictable from the text.")
    res["labels"].setdefault(l, {}).update({
        "classes": classes, "oof_accuracy": oof_acc, "majority_class_accuracy": maj,
        "unpredictable_from_text": bool(unpredictable),
        "confident_learning": {"flagged": int(len(flagged)), "estimated_issue_rate": noise_est, "tickets_counted": int(counted)},
        "confident_joint": C.tolist()})
    # accuracy by confidence (shows where predictions are reliable)
    conf = P.max(1); ok = P.argmax(1) == y
    bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    res["labels"][l]["accuracy_by_confidence"] = [
        {"range": f"{bins[k]:.1f}-{min(bins[k + 1], 1):.1f}", "n": int(((conf >= bins[k]) & (conf < bins[k + 1])).sum()),
         "accuracy": (float(ok[(conf >= bins[k]) & (conf < bins[k + 1])].mean()) if ((conf >= bins[k]) & (conf < bins[k + 1])).any() else None)}
        for k in range(len(bins) - 1)]
    # flagged list
    fl = pd.DataFrame({"id": df["id"].to_numpy()[order], "text": df["__text__"].to_numpy()[order],
                       "label_given": [classes[y[i]] for i in order], "model_suggestion": [classes[sug[i]] for i in order],
                       "margin": np.sort(margin)[::-1]})
    fl.to_csv(os.path.join(a.out, f"flagged_{l}.csv"), index=False)
    # blind review file
    nf = min(a.review_flagged, len(order))
    pick_f = list(order[:nf])
    pool = np.setdiff1d(np.arange(len(y)), flagged)
    pick_c = list(rng.choice(pool, size=min(a.review_control, len(pool)), replace=False))
    rows = [(int(i), "flagged") for i in pick_f] + [(int(i), "control") for i in pick_c]
    rng.shuffle(rows)
    rev = pd.DataFrame({"id": [df["id"].iloc[i] for i, _ in rows], "text": [df["__text__"].iloc[i][:600] for i, _ in rows],
                        "human_label": ""})
    rev.to_csv(os.path.join(a.out, f"review_{l}.csv"), index=False)
    pd.DataFrame({"id": [df["id"].iloc[i] for i, _ in rows], "group": [g for _, g in rows],
                  "label_given": [classes[y[i]] for i, _ in rows],
                  "model_suggestion": [classes[sug[i]] if sug[i] >= 0 else classes[y[i]] for i, _ in rows]}) \
        .to_csv(os.path.join(a.out, f"review_key_{l}.csv"), index=False)
    res["labels"][l]["allowed_labels_for_review"] = classes
    # plot: accuracy vs confidence
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    pts = [(b["range"], b["accuracy"], b["n"]) for b in res["labels"][l]["accuracy_by_confidence"] if b["accuracy"] is not None and b["n"] > 0]
    ax.bar([p[0] for p in pts], [p[1] * 100 for p in pts], color="#0e7490")
    ax.set_xlabel("Model confidence"); ax.set_ylabel("Out-of-fold accuracy (%)"); ax.set_title(f"{l}: accuracy by confidence")
    plt.setp(ax.get_xticklabels(), rotation=30); fig.tight_layout(); fig.savefig(os.path.join(a.out, f"acc_by_conf_{l}.png"), dpi=200); plt.close(fig)

json.dump(res, open(os.path.join(a.out, "audit_results.json"), "w"), indent=2)
print("\nDone. Send me  audit_outputs/audit_results.json")
print("\nOptional but valuable: open audit_outputs/review_<label>.csv, read each ticket and type the label YOU think is right into the")
print("human_label column, using only these names:")
for l in labels:
    if l in res["labels"] and "allowed_labels_for_review" in res["labels"][l]:
        print(f"   {l}: {', '.join(res['labels'][l]['allowed_labels_for_review'])}")
print("Do not look at the other files while labelling. Then run:  python label_audit.py --score-review audit_outputs/review_<label>.csv")
