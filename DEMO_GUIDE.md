# Demo guide (15 min talk + live demo)

**Story:** a detector trained on one network scores ROC-AUC 0.95-0.998 on its own network, but 0.33-0.78 on another one. We measure it, find why, try five fixes, and explain what is still missing.

## Before the defence (once)
```bash
pip install -r requirements.txt
cd 5_analysis && python smoke_test_copy_zainab.py        # < 1 min, must print ALL OK
```

## Live demo (about 3-4 min)
```bash
cd 5_analysis && streamlit run app_copy_zainab.py
```
1. **Main page** - pick a model and a network (UNSW or CSE), upload or use the bundled sample flows -> alerts, confusion matrix, most suspicious flows.
2. Choose a model trained on the *other* network -> point at the many false alarms / missed attacks (the core message).
3. Sidebar page **Mitigation** -> bar chart of the five fixes; none works both ways, domain-leak AUC is about 1.0.

## Where everything is
| Show / answer | File |
|---|---|
| Training live on the laptop | `1_code/Training_Colab_SelfContained_copy_zainab.ipynb` (quick profile) or `1_code/run_training_mac.sh` |
| Main 4x4 results | `5_analysis/results_copy_zainab/main_results.csv`, `roc_four_directions.png` |
| Why it fails | `domain_classifier.csv`, `benign_shift_ks.png`, `ttl_only_tree.csv`, `ablation_table.csv` |
| The fixes | `5_analysis/mitigation_copy_zainab.py`, `mitigation_runs.csv`, `fig_mitigation.png` |
| Models (from scratch) | `5_analysis/models_copy_zainab.py` |
| Report | `5_analysis/report_copy_zainab/report_flat_copy_zainab.pdf` |

## Re-running the fixes (about 55 min on 2 CPUs)
`cd 5_analysis && python mitigation_copy_zainab.py 2`  (results are noisy, about 0.1 ROC-AUC between identical-seed runs; we report it as such).

## Honest limits to say out loud
Only two datasets, 2-3 seeds, no labelled third network, so the proposed robust design (network-independent features, 3+ networks, leave-one-network-out) is a proposal, not a result.
