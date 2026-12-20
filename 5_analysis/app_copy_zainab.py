"""COPY ZAINAB - Streamlit dashboard. Run from the repo root:  streamlit run copies_zainab/app_copy_zainab.py"""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent / "4_project_repo"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd, joblib, torch, streamlit as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score, recall_score
from src import features as F
from src import data as D
from models_copy_zainab import MLP, FTTransformer, AutoEncoder, predict_proba, recon_error

M = HERE / "models"
st.set_page_config(page_title="Network Intrusion Detection", layout="wide")
st.title("Network intrusion detection: cross-dataset demo")
st.caption("Models trained on NF-UNSW-NB15-v2 or NF-CSE-CIC-IDS2018-v2. Binary: attack vs benign. IP columns are never used.")

with st.sidebar:
    src = st.selectbox("Model trained on", ["unsw", "cse"], format_func=lambda s: {"unsw": "UNSW-NB15-v2", "cse": "CSE-CIC-IDS2018-v2"}[s])
    kind = st.selectbox("Model", ["Random Forest", "MLP", "Transformer", "Autoencoder (anomaly)"])
    pre = st.checkbox("Uploaded file is already preprocessed (scaled)", value=False)
    up = st.file_uploader("Flow CSV (43 NetFlow-v2 columns; Label optional)", type="csv")
    use_sample = st.button("Use built-in sample (1000 test flows)")

@st.cache_resource
def load(kind, src):
    if kind == "Random Forest": return joblib.load(M / f"rf_{src}.joblib")
    net = {"MLP": MLP(41), "Transformer": FTTransformer(41), "Autoencoder (anomaly)": AutoEncoder(41)}[kind]
    f = {"MLP": "mlp", "Transformer": "transformer", "Autoencoder (anomaly)": "ae"}[kind]
    net.load_state_dict(torch.load(M / f"{f}_{src}.pt")); return net.eval()

def preprocess(df, src):
    cols = F.load_feature_sets()["all"]
    X = np.clip(np.nan_to_num(df[cols].to_numpy("float64"), nan=0, posinf=0, neginf=0), -1e10, 1e10)
    li = [i for i, c in enumerate(cols) if any(w in c for w in D.LOG_WORDS)]
    X[:, li] = np.log1p(np.clip(X[:, li], 0, None))
    return joblib.load(D.PROCESSED / f"{src}_scaler.joblib").transform(X.astype("float32")).astype("float32")

df = pd.read_csv(M / f"sample_{src}_preprocessed.csv") if use_sample else (pd.read_csv(up) if up else None)
if df is None:
    st.info("Upload a CSV or press the sample button in the sidebar."); st.stop()
cols = F.load_feature_sets()["all"]
if use_sample: pre = True
X = df[cols].to_numpy("float32") if pre else preprocess(df, src)
model = load(kind, src)
if kind == "Random Forest": score = model.predict_proba(X)[:, 1]; thr = st.sidebar.slider("Alert threshold", 0.05, 0.95, 0.5)
elif kind == "Autoencoder (anomaly)":
    score = recon_error(model, X); t0 = json.load(open(M / f"ae_{src}.json"))["threshold"]
    thr = t0 * st.sidebar.slider("Threshold x (95th pct of benign error)", 0.2, 5.0, 1.0)
else: score = predict_proba(model, X); thr = st.sidebar.slider("Alert threshold", 0.05, 0.95, 0.5)
alert = score >= thr
c1, c2, c3 = st.columns(3); c1.metric("Flows", len(df)); c2.metric("Alerts", int(alert.sum())); c3.metric("Alert rate", f"{alert.mean():.1%}")
if "Label" in df:
    y = df["Label"].to_numpy(); tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    st.subheader("Against the true labels")
    a, b, c, d = st.columns(4); a.metric("Recall", f"{recall_score(y, alert, zero_division=0):.3f}"); b.metric("F1", f"{f1_score(y, alert, zero_division=0):.3f}")
    c.metric("False-positive rate", f"{fp / max(fp + tn, 1):.3f}"); d.metric("ROC-AUC", f"{roc_auc_score(y, score):.3f}" if len(set(y)) > 1 else "n/a")
    st.table(pd.DataFrame([[tn, fp], [fn, tp]], index=["true benign", "true attack"], columns=["predicted benign", "predicted attack"]))
fig, ax = plt.subplots(figsize=(7, 3))
if "Label" in df:
    for v, n in [(0, "benign"), (1, "attack")]: ax.hist(np.log10(score[df["Label"] == v] + 1e-9), bins=40, alpha=.6, label=n)
    ax.legend()
else: ax.hist(np.log10(score + 1e-9), bins=40)
ax.axvline(np.log10(thr + 1e-9), color="k", ls="--"); ax.set_xlabel("log10 score"); st.pyplot(fig)
st.subheader("Most suspicious flows"); out = df.copy(); out["score"] = score; out["alert"] = alert
st.dataframe(out.sort_values("score", ascending=False).head(25))
st.warning("Cross-dataset note: models trained on one network detect very few attacks on the other (see report).")
