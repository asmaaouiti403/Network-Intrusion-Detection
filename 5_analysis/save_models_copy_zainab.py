"""COPY ZAINAB - train final models for the dashboard (RF, MLP, Transformer, Autoencoder) on each dataset, save to models/."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / "4_project_repo"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, joblib, torch
from sklearn.ensemble import RandomForestClassifier
from src import data as D
from models_copy_zainab import *
M = Path(__file__).resolve().parent / "models"; M.mkdir(exist_ok=True)
for src in ["unsw", "cse"]:
    Xtr, ytr, Xva, yva, Xte, yte = D.load_dataset(src, "all")
    i = np.random.default_rng(0).choice(len(Xtr), 100_000, replace=False); X, y = Xtr[i], ytr[i]
    joblib.dump(RandomForestClassifier(100, class_weight="balanced", n_jobs=-1, random_state=0, max_depth=20)
                .fit(X, y), M / f"rf_{src}.joblib", compress=3)
    mlp = fit_classifier(MLP(41), X, y, epochs=4); torch.save(mlp.state_dict(), M / f"mlp_{src}.pt")
    tr = fit_classifier(FTTransformer(41), X, y, epochs=3); torch.save(tr.state_dict(), M / f"transformer_{src}.pt")
    ae = fit_autoencoder(AutoEncoder(41), X[y == 0]); torch.save(ae.state_dict(), M / f"ae_{src}.pt")
    thr = float(np.percentile(recon_error(ae, Xva[yva == 0]), 95)); json.dump({"threshold": thr}, open(M / f"ae_{src}.json", "w"))
    # small preprocessed samples for the demo (balanced, from the held-out test split)
    t = np.random.default_rng(1); a, b = np.where(yte == 1)[0], np.where(yte == 0)[0]
    j = np.r_[t.choice(a, 500, replace=False), t.choice(b, 500, replace=False)]
    cols = D.F.load_feature_sets()["all"]
    df = pd.DataFrame(Xte[j], columns=cols); df["Label"] = yte[j]
    df.sample(frac=1, random_state=0).to_csv(M / f"sample_{src}_preprocessed.csv", index=False)
    print("saved", src, flush=True)
