"""
COPY ZAINAB - additive analysis for Deliverable 2.

Reads the team's saved arrays (data/processed/*.npz) through the team's own src.data
functions, and writes ONLY to copies_zainab/results_copy_zainab/. Nothing in src/, data/
or results/ is modified. Run from the repo root:

    python copies_zainab/improvements_copy_zainab.py

Parts
  1. Full baseline metrics (precision, recall, F1, macro-F1, ROC-AUC, PR-AUC, FPR,
     FPR@95% recall, confusion matrix) for all 4 train/test directions.
  2. First ablation: Random Forest on all / no_ports / no_ports_ttl, both directions.
  3. TTL-only decision tree per dataset, in-dataset and cross-dataset.
  4. Benign-only shift: per-feature mean shift and KS statistic (UNSW scaler space).
  5. Domain classifier: can a model tell which network a flow comes from?
"""
import sys, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve)

ROOT = Path(__file__).resolve().parent.parent / "4_project_repo"
sys.path.insert(0, str(ROOT))
from src import data as D          # team code, used read-only
from src import features as F

OUT = Path(__file__).resolve().parent / "results_copy_zainab"
OUT.mkdir(exist_ok=True)
SEED = 42
N_TRAIN = 300_000                  # same subsample size as the original baseline
N_TREES = 100
FEATURE_SETS = ["all", "no_ports", "no_ports_ttl"]
DIRECTIONS = [("unsw", "unsw"), ("cse", "cse"), ("cse", "unsw"), ("unsw", "cse")]


def get_data(source, target, feature_set):
    """Return source train/val and target test (scaled with the source scaler if cross)."""
    if source == target:
        Xtr, ytr, Xva, yva, Xte, yte = D.load_dataset(source, feature_set)
    else:
        Xtr, ytr, Xva, yva, Xte, yte = D.load_cross(source, target, feature_set)
    return Xtr, ytr, Xva, yva, Xte, yte


def subsample(X, y, n, seed=SEED):
    if len(X) <= n:
        return X, y
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    return X[idx], y[idx]


def metrics(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr_c, tpr_c, _ = roc_curve(y, score)
    fpr95 = float(fpr_c[np.searchsorted(tpr_c, 0.95, side="left")]) if tpr_c.max() >= 0.95 else float("nan")
    return dict(
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0),
        macro_F1=f1_score(y, pred, average="macro", zero_division=0),
        ROC_AUC=roc_auc_score(y, score),
        PR_AUC=average_precision_score(y, score),
        FPR=fp / max(fp + tn, 1),
        FPR_at_95_recall=fpr95,
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
        test_attack_rate=float(np.mean(y)),
    )


def run_rf(source, target, feature_set):
    Xtr, ytr, Xva, yva, Xte, yte = get_data(source, target, feature_set)
    Xs, ys = subsample(Xtr, ytr, N_TRAIN)
    rf = RandomForestClassifier(n_estimators=N_TREES, class_weight="balanced",
                                n_jobs=-1, random_state=SEED).fit(Xs, ys)
    s = rf.predict_proba(Xte)[:, 1]
    m = metrics(yte, s, 0.5)
    m.update(train=source, test=target, features=feature_set, n_features=Xtr.shape[1])
    return m, s, yte


def part1_and_2():
    rows, curves = [], {}
    for fs in FEATURE_SETS:
        for src, tgt in DIRECTIONS:
            t0 = time.time()
            m, s, y = run_rf(src, tgt, fs)
            rows.append(m)
            if fs == "all":
                curves[(src, tgt)] = (y, s)
            print(f"[RF] {src}->{tgt} {fs:13s} F1={m['F1']:.3f} rec={m['recall']:.3f} "
                  f"ROC={m['ROC_AUC']:.3f} PR={m['PR_AUC']:.3f} FPR={m['FPR']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "rf_full_metrics_ablation.csv", index=False)
    return pd.DataFrame(rows), curves


def part3_ttl_stump():
    sets = F.load_feature_sets()
    ttl_col = sets["all"].index("MIN_TTL")
    rows = []
    for src, tgt in DIRECTIONS:
        Xtr, ytr, Xva, yva, Xte, yte = get_data(src, tgt, "all")
        for depth in (1, 3):
            dt = DecisionTreeClassifier(max_depth=depth, class_weight="balanced",
                                        random_state=SEED).fit(Xtr[:, [ttl_col]], ytr)
            s = dt.predict_proba(Xte[:, [ttl_col]])[:, 1]
            m = metrics(yte, s, 0.5)
            m.update(train=src, test=tgt, model=f"MIN_TTL-only tree depth {depth}")
            rows.append(m)
            print(f"[TTL] {src}->{tgt} depth{depth} F1={m['F1']:.3f} rec={m['recall']:.3f} "
                  f"ROC={m['ROC_AUC']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ttl_only_tree.csv", index=False)
    return df


def part4_benign_shift():
    """Benign flows only, both test sets expressed in the UNSW-scaler space."""
    sets = F.load_feature_sets()["all"]
    _, _, _, _, Xu, yu = get_data("unsw", "unsw", "all")
    _, _, _, _, Xc, yc = get_data("unsw", "cse", "all")      # CSE test scaled with UNSW scaler
    Bu, Bc = Xu[yu == 0], Xc[yc == 0]
    rows = []
    for j, name in enumerate(sets):
        ks = ks_2samp(Bu[:, j], Bc[:, j]).statistic
        rows.append(dict(feature=name, benign_mean_shift_in_UNSW_std=float(Bc[:, j].mean() - Bu[:, j].mean()),
                         KS=float(ks)))
    df = pd.DataFrame(rows)
    df["abs_shift"] = df["benign_mean_shift_in_UNSW_std"].abs()
    df = df.sort_values("KS", ascending=False).drop(columns="abs_shift")
    df.to_csv(OUT / "benign_only_shift.csv", index=False)
    print(df.head(10).to_string(index=False))
    return df


def part5_domain_classifier():
    """Predict which dataset a flow comes from (UNSW=0, CSE=1). AUC near 1 = strong shift."""
    rows = []
    for fs in FEATURE_SETS:
        _, _, _, _, Xu, yu = get_data("unsw", "unsw", fs)
        _, _, _, _, Xc, yc = get_data("unsw", "cse", fs)
        for label, mask_u, mask_c in [("benign only", yu == 0, yc == 0),
                                      ("all flows", np.ones_like(yu, bool), np.ones_like(yc, bool))]:
            A, B = Xu[mask_u], Xc[mask_c]
            n = min(len(A), len(B), 60_000)
            rng = np.random.default_rng(SEED)
            A, B = A[rng.choice(len(A), n, replace=False)], B[rng.choice(len(B), n, replace=False)]
            X = np.vstack([A, B]); d = np.r_[np.zeros(n), np.ones(n)]
            perm = rng.permutation(len(X)); X, d = X[perm], d[perm]
            h = int(len(X) * 0.7)
            clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED).fit(X[:h], d[:h])
            auc = roc_auc_score(d[h:], clf.predict_proba(X[h:])[:, 1])
            rows.append(dict(features=fs, flows=label, n_per_dataset=n, domain_AUC=float(auc)))
            print(f"[DOMAIN] {fs:13s} {label:12s} AUC={auc:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "domain_classifier.csv", index=False)
    return df


def make_figures(rf_df, curves, shift_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ROC curves for the 4 directions (all features)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for (src, tgt), (y, s) in curves.items():
        f, t, _ = roc_curve(y, s)
        ax.plot(f, t, label=f"{src.upper()}->{tgt.upper()} (AUC {roc_auc_score(y, s):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("Recall"); ax.set_title("Random Forest, all features")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "roc_four_directions.png", dpi=150); plt.close(fig)

    # Ablation bar chart: F1 and ROC-AUC per direction and feature set
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = [f"{s.upper()}->{t.upper()}" for s, t in DIRECTIONS]
    x = np.arange(len(DIRECTIONS)); w = 0.27
    for ax, col in zip(axes, ["F1", "ROC_AUC"]):
        for i, fs in enumerate(FEATURE_SETS):
            vals = [rf_df[(rf_df.train == s) & (rf_df.test == t) & (rf_df.features == fs)][col].iloc[0]
                    for s, t in DIRECTIONS]
            ax.bar(x + (i - 1) * w, vals, w, label=fs)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_title(col.replace("_", "-"))
        ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "ablation_bars.png", dpi=150); plt.close(fig)

    # Top benign shift features by KS
    top = shift_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top["feature"], top["KS"]); ax.set_xlabel("KS statistic (benign UNSW vs benign CSE)")
    ax.set_title("Benign-only distribution shift"); fig.tight_layout()
    fig.savefig(OUT / "benign_shift_ks.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    shift_df = part4_benign_shift()
    dom_df = part5_domain_classifier()
    ttl_df = part3_ttl_stump()
    rf_df, curves = part1_and_2()
    make_figures(rf_df, curves, shift_df)
    print("done ->", OUT)
