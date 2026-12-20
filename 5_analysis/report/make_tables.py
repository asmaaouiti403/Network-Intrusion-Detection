import pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parent / "results_copy_zainab"; L = H.parent / "results_laptop_copy_zainab"
NM = {"RF": "Random Forest", "MLP": "MLP", "Transformer": "FT-Transformer", "AE": "Autoencoder"}
def tex(df, cols, fmt, caption, label, fname, size="\\footnotesize"):
    s = ["\\begin{table}[H]\\centering", size, f"\\caption{{{caption}}}\\label{{{label}}}", "\\begin{tabular}{" + fmt + "}\\toprule",
         " & ".join(cols) + " \\\\\\midrule"]
    for r in df: s.append(" & ".join(str(x) for x in r) + " \\\\")
    s += ["\\bottomrule\\end{tabular}", "\\end{table}"]; (H / fname).write_text("\n".join(s))
pm = lambda a: a.replace("±", "$\\pm$")
# Table: main (seed mean +- std)
d = pd.read_csv(R / "summary_all_features.csv"); rows = []
for _, r in d.iterrows():
    rows.append([NM[r.model], r.train.upper(), r.test.upper(), pm(r.F1), pm(r.recall), pm(r.FPR), pm(r["ROC_AUC"]), pm(r["PR_AUC"]), int(r.runs)])
tex(rows, ["Model", "Train", "Test", "F1", "Recall", "FPR", "ROC-AUC", "PR-AUC", "Runs"], "llllllllr",
    "Main results, all 41 features, mean $\\pm$ std over seeds. Rows with equal train and test dataset are in-dataset results.", "tab:main", "t_main.tex", "\\scriptsize")
# Table: independent re-run in the notebook
d = pd.read_csv(L / "laptop_results_full.csv"); rows = []
for _, r in d.sort_values(["train", "test", "model"], key=lambda c: c.map({"RF": 0, "MLP": 1, "Transformer": 2, "AE": 3}) if c.name == "model" else c).iterrows():
    rows.append([NM[r.model], r.train.upper(), r.test.upper(), f"{r.F1:.3f}", f"{r.recall:.3f}", f"{r.FPR:.3f}", f"{r.ROC_AUC:.3f}", int(r.TN), int(r.FP), int(r.FN), int(r.TP)])
tex(rows, ["Model", "Train", "Test", "F1", "Recall", "FPR", "ROC-AUC", "TN", "FP", "FN", "TP"], "lllllllrrrr",
    "Independent re-run of all models by the training notebook (seed 0, one run each), with confusion-matrix counts.", "tab:rerun", "t_rerun.tex", "\\scriptsize")
# Ablation
d = pd.read_csv(R / "ablation_table.csv"); rows = [[r.model, r.features.replace("_", "\\_"), r["F1 unsw→unsw"], r["F1 cse→cse"], r["AUC unsw→cse"], r["AUC cse→unsw"]] for _, r in d.iterrows()]
tex(rows, ["Model", "Features", "F1 U$\\to$U", "F1 C$\\to$C", "AUC U$\\to$C", "AUC C$\\to$U"], "llrrrr",
    "Ablation (seed means). F1 is in-dataset; AUC is cross-dataset ROC-AUC (U = UNSW, C = CSE). Ablation rows for the Transformer use one seed.", "tab:abl", "t_abl.tex")
# TTL tree
d = pd.read_csv(R / "ttl_only_tree.csv"); rows = [[r.model.replace("MIN_TTL-only tree ", ""), r.train.upper(), r.test.upper(), f"{r.recall:.3f}", f"{r.ROC_AUC:.3f}"] for _, r in d.iterrows()]
tex(rows, ["Tree", "Train", "Test", "Recall", "ROC-AUC"], "lllrr", "Decision trees that see only MIN\\_TTL.", "tab:ttl", "t_ttl.tex")
# shift
d = pd.read_csv(R / "benign_only_shift.csv").head(6); rows = [[r.feature.replace("_", "\\_"), f"{r.benign_mean_shift_in_UNSW_std:+.2f}", f"{r.KS:.3f}"] for _, r in d.iterrows()]
tex(rows, ["Feature", "Mean shift (UNSW std)", "KS"], "lrr", "Benign UNSW versus benign CSE: largest Kolmogorov--Smirnov distances.", "tab:shift", "t_shift.tex")
d = pd.read_csv(H.parent / "results_colab_gpu_copy_zainab" / "colab_gpu_results_full.csv"); rows = []
for _, r in d.sort_values(["train", "test", "model"], key=lambda c: c.map({"RF": 0, "MLP": 1, "Transformer": 2, "AE": 3}) if c.name == "model" else c).iterrows():
    rows.append([NM[r.model], r.train.upper(), r.test.upper(), f"{r.F1:.3f}", f"{r.recall:.3f}", f"{r.FPR:.3f}", f"{r.ROC_AUC:.3f}", int(r.TN), int(r.FP), int(r.FN), int(r.TP)])
tex(rows, ["Model", "Train", "Test", "F1", "Recall", "FPR", "ROC-AUC", "TN", "FP", "FN", "TP"], "lllllllrrrr",
    "Third run: all models trained in the Colab notebook on a Tesla T4 GPU (seed 0, one run each), with confusion-matrix counts.", "tab:gpu", "t_gpu.tex", "\\scriptsize")
d = pd.read_csv(H.parent / "results_mac_copy_zainab" / "laptop_results_full.csv"); rows = []
for _, r in d.sort_values(["train", "test", "model"], key=lambda c: c.map({"RF": 0, "MLP": 1, "Transformer": 2, "AE": 3}) if c.name == "model" else c).iterrows():
    rows.append([NM[r.model], r.train.upper(), r.test.upper(), f"{r.F1:.3f}", f"{r.recall:.3f}", f"{r.FPR:.3f}", f"{r.ROC_AUC:.3f}", int(r.TN), int(r.FP), int(r.FN), int(r.TP)])
tex(rows, ["Model", "Train", "Test", "F1", "Recall", "FPR", "ROC-AUC", "TN", "FP", "FN", "TP"], "lllllllrrrr",
    "Fourth run: all models trained in the notebook on a personal Mac laptop (Intel CPU, seed 0, one run each), with confusion-matrix counts.", "tab:mac", "t_mac.tex", "\\scriptsize")
g = pd.read_csv(R / "all_runs_comparison.csv"); rows = []
for _, r in g.sort_values(["dir", "model"], key=lambda c: c.map({"RF": 0, "MLP": 1, "Transformer": 2, "AE": 3}) if c.name == "model" else c).iterrows():
    rows.append([r["dir"].replace("->", "$\\to$"), NM[r.model], int(r.n), f"{r.auc_mean:.3f}", f"{r.auc_min:.3f}--{r.auc_max:.3f}", f"{r.rec_min:.2f}--{r.rec_max:.2f}", f"{r.fpr_min:.3f}--{r.fpr_max:.3f}"])
tex(rows, ["Direction", "Model", "Runs", "Mean ROC-AUC", "ROC-AUC range", "Recall range", "FPR range"], "llrrrrr",
    "All runs together (3 main seeds, cloud CPU re-run, Colab T4 run and Mac run; the Transformer has one run fewer). Ranges are minimum--maximum over runs.", "tab:runs", "t_runs.tex", "\\scriptsize")
print("tables ok")
# Extended metrics promised in the proposal: accuracy, macro-F1, FPR at 95% recall (seed means, all 41 features)
d = pd.read_csv(R / "main_results.csv"); d = d[d.features == "all"].copy()
d["accuracy"] = (d.TN + d.TP) / (d.TN + d.FP + d.FN + d.TP)
g = d.groupby(["model", "train", "test"])[["accuracy", "macro_F1", "FPR_at_95_recall", "test_attack_rate"]].mean().reset_index()
g["o"] = g.model.map({"RF": 0, "MLP": 1, "Transformer": 2, "AE": 3}); g = g.sort_values(["train", "test", "o"], ascending=[False, False, True])
rows = [[NM[r.model], r.train.upper(), r.test.upper(), f"{r.test_attack_rate:.3f}", f"{r.accuracy:.3f}", f"{r.macro_F1:.3f}", f"{r.FPR_at_95_recall:.3f}"] for _, r in g.iterrows()]
tex(rows, ["Model", "Train", "Test", "Attack share", "Accuracy", "Macro-F1", "FPR at 95\\% recall"], "lllrrrr",
    "Extended metrics of the main runs (all 41 features, mean over seeds). Accuracy is high for the all-benign guess on UNSW, so it is shown only for completeness.", "tab:extra", "t_extra.tex", "\\scriptsize")
# Mitigation experiments (2 seeds)
m = pd.read_csv(R / "mitigation_runs.csv")
LAB = {"base": "FT-Transformer, source scaler (baseline)", "own_scale": "FT-Transformer, target's own scaler", "fewshot_1000": "FT-Transformer + 1,000 labelled target flows",
       "dann": "Domain-adversarial FT-Transformer", "ae_base": "Autoencoder, source threshold (baseline)", "ae_own_scale": "Autoencoder, target's own scaler, source threshold",
       "ae_calibrated": "Autoencoder, target's own scaler, threshold from 2,000 benign target flows"}
g = m.groupby(["source", "target", "method"])[["ROC_AUC", "recall", "FPR", "leak_auc"]].mean().reset_index(); rows = []
for (s_, t_) in [("unsw", "cse"), ("cse", "unsw")]:
    for k in LAB:
        r = g[(g.source == s_) & (g.target == t_) & (g.method == k)].iloc[0]
        rows.append([f"{s_.upper()}$\\to${t_.upper()}", LAB[k], f"{r.ROC_AUC:.3f}", f"{r.recall:.3f}", f"{r.FPR:.3f}", "--" if pd.isna(r.leak_auc) else f"{r.leak_auc:.3f}"])
tex(rows, ["Direction", "Variant", "ROC-AUC", "Recall", "FPR", "Domain leak AUC"], "llrrrr",
    "Mitigation attempts (mean of 2 seeds; the target test split is used only for evaluation). Domain leak AUC: ROC-AUC of a logistic regression that predicts the network from the frozen [CLS] embedding (0.5 = no leak).", "tab:mitig", "t_mitig.tex", "\\scriptsize")
