"""COPY ZAINAB - main experiments. 4 models x {unsw,cse} sources x 3 feature sets x seeds.
Each trained model is evaluated on its own test set (in-dataset) and on the other dataset's test set
(cross-dataset, source scaler, nothing refitted). Output: results_copy_zainab/main_results.csv (resumable)."""
import sys, time, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / "4_project_repo"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src import data as D
from improvements_copy_zainab import metrics
from models_copy_zainab import *

OUT = Path(__file__).resolve().parent / "results_copy_zainab" / "main_results.csv"
FS = ["all", "no_ports", "no_ports_ttl"]
N_NN, N_RF = 100_000, 300_000
SEEDS = {"RF": [0, 1, 2], "MLP": [0, 1, 2], "AE": [0, 1, 2], "Transformer": [0, 1]}


def sub(X, y, n, seed):
    if len(X) <= n: return X, y
    i = np.random.default_rng(seed).choice(len(X), n, replace=False); return X[i], y[i]


def done_keys():
    if not OUT.exists(): return set()
    d = pd.read_csv(OUT); return set(zip(d.model, d.source, d.features, d.seed))


def run_one(model, src, fs, seed):
    tgt = "cse" if src == "unsw" else "unsw"
    Xtr, ytr, Xva, yva, Xs, ys = D.load_dataset(src, fs)
    _, _, _, _, Xt, yt = D.load_cross(src, tgt, fs)
    d = Xtr.shape[1]; Xn, yn = sub(Xtr, ytr, N_NN, seed)
    if model == "RF":
        Xr, yr = sub(Xtr, ytr, N_RF, seed)
        m = RandomForestClassifier(100, class_weight="balanced", n_jobs=-1, random_state=seed).fit(Xr, yr)
        f = lambda X: m.predict_proba(X)[:, 1]; thr = 0.5
    elif model in ("MLP", "Transformer"):
        net = MLP(d) if model == "MLP" else FTTransformer(d)
        fit_classifier(net, Xn, yn, epochs=4 if model == "MLP" else 3, seed=seed)
        f = lambda X: predict_proba(net, X); thr = 0.5
    else:  # autoencoder, trained on benign flows only, threshold = 95th pct of benign validation error
        ae = AutoEncoder(d); fit_autoencoder(ae, Xn[yn == 0], seed=seed)
        thr = float(np.percentile(recon_error(ae, Xva[yva == 0]), 95)); f = lambda X: recon_error(ae, X)
    rows = []
    for test, X, y in [(src, Xs, ys), (tgt, Xt, yt)]:
        r = metrics(y, f(X), thr)
        r.update(model=model, source=src, train=src, test=test, features=fs, seed=seed, n_features=d,
                 setting="in-dataset" if test == src else "cross-dataset")
        rows.append(r)
    return rows


if __name__ == "__main__":
    only = sys.argv[1:]  # optional model filter
    for model in (only or ["RF", "MLP", "AE", "Transformer"]):
        for src in ["unsw", "cse"]:
            for fs in FS:
                for seed in SEEDS[model]:
                    if model == "Transformer" and fs != "all" and seed != 0: continue
                    if (model, src, fs, seed) in done_keys(): continue
                    t = time.time(); rows = run_one(model, src, fs, seed)
                    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                    print(f"{model:11s} {src}->* {fs:13s} s{seed} " + " | ".join(
                        f"{r['test']}: F1={r['F1']:.3f} rec={r['recall']:.3f} AUC={r['ROC_AUC']:.3f}" for r in rows)
                          + f" ({time.time()-t:.0f}s)", flush=True)
    print("done")
