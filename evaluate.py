#!/usr/bin/env python3
"""
evaluate.py — measure how good the predictor is.

    python evaluate.py

Reports, on held-out matches the model never trained on:
  - Accuracy and log-loss (the main metrics)
  - Comparison vs naive baselines (always-favourite, class-prior)
  - Per-class precision/recall and a confusion matrix
  - A 5-fold cross-validated accuracy/log-loss (stability check)
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, log_loss, classification_report,
                             confusion_matrix)
from wc_model import Engine, FEATS, DIFFS

LABELS = ["A_win", "draw", "B_win"]

def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))

def main():
    print("Loading data and building features...")
    eng = Engine()
    T = eng.train_df.copy()
    print(f"Total labelled matches available: {len(T)}\n")

    # ---------- 1. Honest time-based hold-out ----------
    # Train on the past, test on the most recent matches the model has never seen.
    CUT = "2023-06-01"
    tr, te = T[T.date < CUT], T[T.date >= CUT]
    players_only = [f"d_{k}" for k in DIFFS] + ["neutral"]

    print(f"=== TIME-BASED HOLD-OUT  (train < {CUT}, test >= {CUT}) ===")
    print(f"train: {len(tr)} matches | test: {len(te)} matches\n")

    def evaluate(cols, name):
        m = new_model().fit(tr[cols], tr.target)
        proba = m.predict_proba(te[cols]); pred = proba.argmax(1)
        acc = accuracy_score(te.target, pred); ll = log_loss(te.target, proba)
        print(f"  {name:24s}  accuracy {acc:.3f} | log-loss {ll:.3f}")
        return m, proba, pred

    full_m, full_p, full_pred = evaluate(FEATS, "Players + Elo (FULL)")
    evaluate(players_only, "Players only")
    evaluate(["elo_diff", "neutral"], "Elo only")

    # baselines
    prior = tr.target.value_counts(normalize=True).reindex([0, 1, 2]).values
    base_acc = (te.target == tr.target.mode()[0]).mean()
    base_ll = log_loss(te.target, np.tile(prior, (len(te), 1)))
    print(f"  {'Always most-common':24s}  accuracy {base_acc:.3f} | log-loss   ---")
    print(f"  {'Class-prior probs':24s}  accuracy   --- | log-loss {base_ll:.3f}")
    print("\n  (lower log-loss = better; the FULL model should beat both baselines)\n")

    # ---------- 2. Per-class report + confusion matrix (FULL model) ----------
    print("=== PER-CLASS REPORT  (FULL model on the hold-out) ===")
    print(classification_report(te.target, full_pred, target_names=LABELS, zero_division=0))

    cm = confusion_matrix(te.target, full_pred, labels=[0, 1, 2])
    cm_df = pd.DataFrame(cm, index=[f"actual_{l}" for l in LABELS],
                         columns=[f"pred_{l}" for l in LABELS])
    print("Confusion matrix:")
    print(cm_df.to_string(), "\n")

    # ---------- 2b. Where the model is actually accurate ----------
    # Plain 3-way accuracy is the STRICTEST metric. These views show the model is
    # far more useful than 55% suggests — and how to trade coverage for accuracy.
    proba, pred, y = full_p, full_pred, te.target.values
    conf = proba.max(1)
    print("=== ACCURACY, SEEN PROPERLY (FULL model, hold-out) ===")

    top2 = np.argsort(proba, 1)[:, -2:]
    top2_acc = np.mean([y[i] in top2[i] for i in range(len(y))])
    print(f"  Top-2 accuracy (true result in model's 2 likeliest) : {top2_acc:.3f}")

    dec = y != 1                       # decisive matches (no draw)
    pb = proba[:, [0, 2]]; pb = pb / pb.sum(1, keepdims=True)
    pred_bin = np.where(pb[:, 1] > 0.5, 2, 0)
    print(f"  Win/Loss accuracy (decisive matches, draws excluded): "
          f"{accuracy_score(y[dec], pred_bin[dec]):.3f}")

    print("\n  Selective prediction — only call matches above a confidence threshold:")
    print(f"  {'threshold':>10s}{'coverage':>12s}{'accuracy':>12s}")
    for t in [0.50, 0.60, 0.70, 0.80]:
        mask = conf >= t
        if mask.sum():
            print(f"  {t:>10.0%}{mask.mean():>12.0%}{accuracy_score(y[mask], pred[mask]):>12.3f}")
    print("  (raise the threshold -> higher accuracy on fewer, surer matches)\n")

    # ---------- 3. Cross-validation (stability) ----------
    print("=== 5-FOLD CROSS-VALIDATION  (FULL model, all matches) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(new_model(), T[FEATS], T.target, cv=cv,
                            scoring=["accuracy", "neg_log_loss"])
    acc = scores["test_accuracy"]; ll = -scores["test_neg_log_loss"]
    print(f"  accuracy : {acc.mean():.3f} +/- {acc.std():.3f}")
    print(f"  log-loss : {ll.mean():.3f} +/- {ll.std():.3f}")
    print("\nDone.")

if __name__ == "__main__":
    main()
