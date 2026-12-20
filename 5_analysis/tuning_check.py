"""COPY ZAINAB - does tuning matter? Sensitivity study on the VALIDATION split only (test sets are never used for choices).
Baseline settings vs variants for each model. Output: results_copy_zainab/tuning_check.csv"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / "4_project_repo"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from src import data as D
from models_copy_zainab import *
OUT = Path(__file__).resolve().parent / "results_copy_zainab" / "tuning_check.csv"

def sub(X, y, n, seed=0):
    if len(X) <= n: return X, y
    i = np.random.default_rng(seed).choice(len(X), n, replace=False); return X[i], y[i]
def log(rows, **kw):
    rows.append(kw); pd.DataFrame(rows).to_csv(OUT, index=False); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}, flush=True)

rows = []
for src in ["unsw", "cse"]:
    Xtr, ytr, Xva, yva, _, _ = D.load_dataset(src, "all"); d = Xtr.shape[1]
    def ev(model, name, variant, score, t0, seed=0):
        log(rows, source=src, model=name, variant=variant, val_ROC_AUC=roc_auc_score(yva, score), val_PR_AUC=average_precision_score(yva, score),
            val_F1_at_0_5=f1_score(yva, score >= 0.5), seconds=time.time() - t0)
    # Random Forest
    for name, kw, n in [("base 100 trees, 300k", dict(n_estimators=100), 300_000), ("300 trees", dict(n_estimators=300), 300_000),
                        ("max_depth 20", dict(n_estimators=100, max_depth=20), 300_000), ("min_samples_leaf 5", dict(n_estimators=100, min_samples_leaf=5), 300_000),
                        ("all training flows", dict(n_estimators=100), len(Xtr))]:
        t0 = time.time(); X, y = sub(Xtr, ytr, n)
        rf = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=0, **kw).fit(X, y); ev(rf, "RF", name, rf.predict_proba(Xva)[:, 1], t0)
    # MLP
    for name, h, ep, n in [("base h128, 4 ep, 100k", 128, 4, 100_000), ("h64", 64, 4, 100_000), ("h256", 256, 4, 100_000), ("10 epochs", 128, 10, 100_000), ("300k flows", 128, 4, 300_000)]:
        t0 = time.time(); X, y = sub(Xtr, ytr, n); m = fit_classifier(MLP(d, h), X, y, epochs=ep); ev(m, "MLP", name, predict_proba(m, Xva), t0)
    # Transformer
    for name, ep, n in [("base 3 ep, 100k", 3, 100_000), ("10 epochs", 10, 100_000), ("300k flows", 3, 300_000)]:
        t0 = time.time(); X, y = sub(Xtr, ytr, n); m = fit_classifier(FTTransformer(d), X, y, epochs=ep); ev(m, "Transformer", name, predict_proba(m, Xva), t0)
    # Autoencoder (benign-only): validation ROC-AUC from reconstruction error (higher error = attack); F1 at the 95th-percentile threshold
    Xb = Xtr[ytr == 0]; Xb = sub(Xb, np.zeros(len(Xb)), 100_000)[0]
    for name, bn, ep in [("base bottleneck 8, 8 ep", 8, 8), ("bottleneck 4", 4, 8), ("bottleneck 16", 16, 8), ("30 epochs", 8, 30)]:
        t0 = time.time(); ae = fit_autoencoder(AutoEncoder(d, bn), Xb, epochs=ep); e = recon_error(ae, Xva); thr = np.percentile(e[yva == 0], 95)
        log(rows, source=src, model="AE", variant=name, val_ROC_AUC=roc_auc_score(yva, e), val_PR_AUC=average_precision_score(yva, e),
            val_F1_at_0_5=f1_score(yva, e >= thr), seconds=time.time() - t0)
print("done")
