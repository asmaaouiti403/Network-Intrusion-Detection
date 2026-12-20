"""COPY ZAINAB - mitigation experiments for cross-network transfer (target labels are NOT used for adaptation,
except in the explicit few-shot variant). Python mitigation_copy_zainab.py [n_seeds]

Per direction S->T and seed:
  base      FT-Transformer trained on S, target scaled with the SOURCE scaler (the project's strict protocol)
  own_scale same model, target scaled with its OWN scaler (needs unlabeled target flows only)
  dann      domain-adversarial FT-Transformer: labeled S + UNLABELED target train flows, gradient reversal
            on the [CLS] embedding; target scaled with its own scaler
  fewshot   own_scale model fine-tuned on 1,000 labeled target flows
  ae_*      Autoencoder (benign S): fixed source threshold vs threshold re-calibrated on 2,000 benign target flows
  leak_*    ROC-AUC of a logistic regression that predicts the network from the frozen [CLS] embedding (0.5 = no leak)
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "4_project_repo"))
from src import data as D
from models_copy_zainab import FTTransformer, AutoEncoder, fit_autoencoder, recon_error, predict_proba, _batches
from improvements_copy_zainab import metrics, subsample

torch.set_num_threads(2)
N_TRAIN, EPOCHS, BS = 100_000, 3, 1024
OUT = HERE / "results_copy_zainab"; OUT.mkdir(exist_ok=True)


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a): ctx.a = a; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.a * g, None


class DANN(FTTransformer):
    def __init__(s, d):
        super().__init__(d)
        s.dom = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    def embed(s, x):
        t = torch.cat([s.cls.expand(len(x), -1, -1), s.tokens(x)], 1)
        return s.enc(t)[:, 0]
    def forward(s, x): return s.head(s.embed(x)).squeeze(-1)


def pos_weight(y): return torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6)).clamp(max=10.0)


def train(model, Xs, ys, Xt=None, epochs=EPOCHS, lr=2e-3, seed=0, bs=BS):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xs_t, ys_t = torch.from_numpy(Xs), torch.from_numpy(ys.astype("float32"))
    lf = nn.BCEWithLogitsLoss(pos_weight=pos_weight(ys)); bd = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xs) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    Xt_t = torch.from_numpy(Xt) if Xt is not None else None
    model.train(); k = 0
    for _ in range(epochs):
        for b in _batches(len(Xs), bs, rng):
            opt.zero_grad(); xs = Xs_t[b]
            if Xt_t is None:
                loss = lf(model(xs), ys_t[b])
            else:
                p = k / steps; alpha = 2 / (1 + np.exp(-10 * p)) - 1
                xt = Xt_t[torch.from_numpy(rng.integers(0, len(Xt_t), len(b)))]
                es, et = model.embed(xs), model.embed(xt)
                dl = bd(model.dom(GRL.apply(torch.cat([es, et]), float(alpha))).squeeze(-1),
                        torch.cat([torch.zeros(len(es)), torch.ones(len(et))]))
                loss = lf(model.head(es).squeeze(-1), ys_t[b]) + dl
            loss.backward(); opt.step(); sch.step(); k += 1
    return model


def embed(m, x):
    t = torch.cat([m.cls.expand(len(x), -1, -1), m.tokens(x)], 1)
    return m.enc(t)[:, 0]


@torch.no_grad()
def embeddings(model, X, n=20000, seed=0):
    model.eval(); idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    out = [embed(model, torch.from_numpy(X[idx][i:i + 4096])).numpy() for i in range(0, len(idx), 4096)]
    return np.concatenate(out)


def leak(model, Xa, Xb):
    ea, eb = embeddings(model, Xa), embeddings(model, Xb)
    n = min(len(ea), len(eb)); E = np.vstack([ea[:n], eb[:n]]); d = np.r_[np.zeros(n), np.ones(n)]
    h = np.random.default_rng(0).permutation(len(E)); c = len(E) // 2
    clf = LogisticRegression(max_iter=300).fit(E[h[:c]], d[h[:c]])
    return roc_auc_score(d[h[c:]], clf.predict_proba(E[h[c:]])[:, 1])


def row(name, S, T, seed, m, **extra):
    r = dict(method=name, source=S, target=T, seed=seed, **m, **extra); print(f"  {name:14s} AUC={m['ROC_AUC']:.3f} rec={m['recall']:.3f} FPR={m['FPR']:.3f}", flush=True); return r


def run(S, T, seed):
    rows = []; t0 = time.time()
    Xtr, ytr, Xva, yva, _, _ = D.load_dataset(S)
    Ttr, tytr, _, _, Tte_own, yte = D.load_dataset(T)
    Tte_src = D.load_cross(S, T)[4]
    Xs, ys = subsample(Xtr, ytr, N_TRAIN, 42 + seed)
    Tu, _ = subsample(Ttr, tytr, N_TRAIN, 7 + seed)          # unlabeled target flows (labels never read)
    d = Xs.shape[1]
    print(f"== {S}->{T} seed {seed}", flush=True)
    base = train(FTTransformer(d), Xs, ys, seed=seed)
    rows.append(row("base", S, T, seed, metrics(yte, predict_proba(base, Tte_src), .5)))
    rows.append(row("own_scale", S, T, seed, metrics(yte, predict_proba(base, Tte_own), .5)))
    # few-shot fine-tuning on 1,000 labeled target flows
    ft = FTTransformer(d); ft.load_state_dict(base.state_dict())
    fi = np.random.default_rng(seed).choice(len(Ttr), 1000, replace=False)
    ft = train(ft, Ttr[fi], tytr[fi], epochs=3, lr=5e-4, seed=seed, bs=128)
    rows.append(row("fewshot_1000", S, T, seed, metrics(yte, predict_proba(ft, Tte_own), .5)))
    # domain-adversarial
    dn = train(DANN(d), Xs, ys, Xt=Tu, seed=seed)
    lk_b = leak(base, Xs, Tu); lk_d = leak(dn, Xs, Tu)
    rows.append(row("dann", S, T, seed, metrics(yte, predict_proba(dn, Tte_own), .5), leak_auc=lk_d))
    rows[1]["leak_auc"] = leak(base, Xs, Tu)
    rows[0]["leak_auc"] = lk_b
    # autoencoder: fixed vs re-calibrated threshold
    ae = fit_autoencoder(AutoEncoder(d), Xtr[ytr == 0][:N_TRAIN], seed=seed)
    thr_src = np.percentile(recon_error(ae, Xva[yva == 0]), 95)
    tb = Ttr[tytr == 0]; tb = tb[np.random.default_rng(seed).choice(len(tb), 2000, replace=False)]
    thr_cal = np.percentile(recon_error(ae, tb), 95)
    for nm, Xte, thr in [("ae_base", Tte_src, thr_src), ("ae_own_scale", Tte_own, thr_src), ("ae_calibrated", Tte_own, thr_cal)]:
        e = recon_error(ae, Xte); rows.append(row(nm, S, T, seed, metrics(yte, e, thr)))
    print(f"  ({time.time() - t0:.0f}s) leak base={lk_b:.3f} dann={lk_d:.3f}", flush=True)
    return rows


if __name__ == "__main__":
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    allr = []
    for seed in range(ns):
        for S, T in [("unsw", "cse"), ("cse", "unsw")]:
            allr += run(S, T, seed)
            pd.DataFrame(allr).to_csv(OUT / "mitigation_runs.csv", index=False)
