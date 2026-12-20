"""COPY ZAINAB - summary tables and figures from main_results.csv."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parent / "results_copy_zainab"
d = pd.read_csv(R / "main_results.csv")
ORDER = ["RF", "MLP", "Transformer", "AE"]
NAMES = {"RF": "Random Forest", "MLP": "MLP", "Transformer": "FT-Transformer", "AE": "Autoencoder"}
M = ["F1", "recall", "FPR", "ROC_AUC", "PR_AUC"]

def summary(fs="all"):
    g = d[d.features == fs].groupby(["model", "train", "test"])
    mean, std, n = g[M].mean(), g[M].std().fillna(0), g.size()
    out = mean.copy()
    for m in M: out[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(mean[m], std[m])]
    out["runs"] = n; out = out.reset_index()
    out["k"] = out.model.map({m: i for i, m in enumerate(ORDER)})
    out["s"] = out.apply(lambda r: 0 if r.train == r.test else 1, axis=1)
    return out.sort_values(["s", "train", "k"]).drop(columns=["k", "s"]), mean.reset_index()

main_txt, main_num = summary("all")
main_txt.to_csv(R / "summary_all_features.csv", index=False); main_num.to_csv(R / "summary_all_features_numeric.csv", index=False)

# Figure 1: in-dataset vs cross-dataset ROC-AUC and recall, per model
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, met in zip(axes, ["ROC_AUC", "recall"]):
    x = np.arange(len(ORDER)); w = 0.2
    for i, (tr, te) in enumerate([("unsw", "unsw"), ("cse", "cse"), ("unsw", "cse"), ("cse", "unsw")]):
        v = [main_num[(main_num.model == m) & (main_num.train == tr) & (main_num.test == te)][met].iloc[0] for m in ORDER]
        ax.bar(x + (i - 1.5) * w, v, w, label=f"{tr.upper()}→{te.upper()}", hatch="" if tr == te else "//")
    ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ORDER], fontsize=8); ax.set_title(met.replace("_", "-") + " (mean of seeds, all features)")
    ax.set_ylim(0, 1.05); ax.axhline(0.5 if met == "ROC_AUC" else 0, color="k", lw=.6, ls=":")
axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(R / "fig_models_in_vs_cross.png", dpi=160); plt.close(fig)

# Figure 2: ablation, ROC-AUC cross-dataset per feature set per model (seed-mean)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (tr, te) in zip(axes, [("unsw", "cse"), ("cse", "unsw")]):
    x = np.arange(len(ORDER)); w = 0.27
    for i, fs in enumerate(["all", "no_ports", "no_ports_ttl"]):
        v = [d[(d.model == m) & (d.train == tr) & (d.test == te) & (d.features == fs)].ROC_AUC.mean() for m in ORDER]
        ax.bar(x + (i - 1) * w, v, w, label=fs)
    ax.axhline(0.5, color="k", lw=.6, ls=":"); ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ORDER], fontsize=8)
    ax.set_title(f"Cross-dataset ROC-AUC, train {tr.upper()} → test {te.upper()}"); ax.set_ylim(0, 1.05)
axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(R / "fig_ablation_cross.png", dpi=160); plt.close(fig)

# Ablation table (in-dataset F1 and cross ROC-AUC, seed means)
rows = []
for m in ORDER:
    for fs in ["all", "no_ports", "no_ports_ttl"]:
        r = {"model": NAMES[m], "features": fs}
        for tr, te in [("unsw", "unsw"), ("cse", "cse"), ("unsw", "cse"), ("cse", "unsw")]:
            s = d[(d.model == m) & (d.train == tr) & (d.test == te) & (d.features == fs)]
            r[f"F1 {tr}→{te}" if tr == te else f"AUC {tr}→{te}"] = round(s.F1.mean() if tr == te else s.ROC_AUC.mean(), 3)
        rows.append(r)
pd.DataFrame(rows).to_csv(R / "ablation_table.csv", index=False)
print(summary("all")[0].to_string()); print(pd.DataFrame(rows).to_string())
