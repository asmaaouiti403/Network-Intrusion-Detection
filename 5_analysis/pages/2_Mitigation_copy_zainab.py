"""Dashboard page: can the detector be made to work on a new network? (results of mitigation_copy_zainab.py)"""
from pathlib import Path
import pandas as pd, streamlit as st

st.title("Can we make it work on a new network?")
st.write("Five fixes were tried on the FT-Transformer and the Autoencoder (2 seeds). Direction = network the model was trained on -> network it is tested on.")
f = Path(__file__).resolve().parent.parent / "results_copy_zainab" / "mitigation_runs.csv"
d = pd.read_csv(f)
names = {"base": "Baseline (source scaler)", "own_scale": "Per-network scaling", "dann": "Domain-adversarial (DANN)",
         "fewshot_1000": "Fine-tune on 1,000 labelled target flows", "ae_base": "Autoencoder baseline",
         "ae_own_scale": "Autoencoder + per-network scaling", "ae_calibrated": "Autoencoder + threshold from 2,000 benign target flows"}
d["Fix"] = d["method"].map(names); d["Direction"] = d["source"].str.upper() + " -> " + d["target"].str.upper()
t = d.groupby(["Fix", "Direction"])[["ROC_AUC", "recall", "FPR"]].mean().round(3).reset_index()
metric = st.radio("Metric", ["ROC_AUC", "recall", "FPR"], horizontal=True)
st.bar_chart(t.pivot(index="Fix", columns="Direction", values=metric))
st.dataframe(t, hide_index=True, use_container_width=True)
st.info("Take-away: no single fix works in both directions. The network identity stays fully visible in the learned features "
        "(domain-leak AUC about 1.0 for every model, including DANN), so a detector needs labelled data or calibration on the new network.")
