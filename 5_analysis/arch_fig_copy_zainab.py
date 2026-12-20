import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6)
def box(x, y, w, h, t, c="#dbe8f7"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=c, ec="#33506f", lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#33506f"))
box(0.1, 3.2, 1.9, 1.0, "NF-UNSW-NB15-v2\n2.39M flows, 43 features", "#f3e3c3"); box(0.1, 1.7, 1.9, 1.0, "NF-CSE-CIC-IDS2018-v2\nall attacks + 5% benign", "#f3e3c3")
box(2.5, 2.3, 2.0, 1.4, "Preparation\nconnection key, dedup,\ngrouped 70/15/15 split,\nlog1p + scaler (train only),\ndrop IPs: 41 features")
box(5.0, 3.4, 1.9, 0.9, "Random Forest\n(baseline)"); box(5.0, 2.4, 1.9, 0.9, "MLP\n(baseline)"); box(5.0, 1.4, 1.9, 0.9, "FT-Transformer\n(feature tokens)", "#cfe9d4"); box(5.0, 0.4, 1.9, 0.9, "Autoencoder\n(benign only)", "#cfe9d4")
box(7.4, 2.3, 1.7, 1.4, "Evaluation\nin-dataset test\ncross-dataset test\n(source scaler)")
box(9.4, 2.3, 1.5, 1.4, "Outputs\nmetrics, ablation,\nStreamlit dashboard", "#f3e3c3")
arr(2.0, 3.7, 2.5, 3.2); arr(2.0, 2.2, 2.5, 2.8)
for y in (3.85, 2.85, 1.85, 0.85): arr(4.5, 3.0, 5.0, y); arr(6.9, y, 7.4, 3.0)
arr(9.1, 3.0, 9.4, 3.0)
ax.text(5.95, 4.45, "models trained on one dataset", ha="center", fontsize=8, style="italic")
fig.savefig("report_copy_zainab/images/architecture.png", dpi=170, bbox_inches="tight")
