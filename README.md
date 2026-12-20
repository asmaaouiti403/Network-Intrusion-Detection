# Network Intrusion Detection Using Deep Learning (CS495)

| Folder | Content |
|---|---|
| `1_code/` | Self-contained training notebook + Mac/Linux launcher (`run_training_mac.sh`). The notebook uses `4_project_repo/` if it is found next to it, otherwise it clones the public repo (Colab). Output goes to `results_run/`. |
| `2_training_run/` | Executed full run on the Mac laptop. |
| `3_results/` | Results table, curves and confusion matrices of that run (`quick_run/` = smoke test). |
| `4_project_repo/` | Team repository (Deliverables 1-2, `src/`, processed data). Unchanged. |
| `5_analysis/` | Model code, experiments, result tables of all runs, saved models, Streamlit dashboard, LaTeX report sources (`report_copy_zainab/`). |

Dashboard: `cd 5_analysis && streamlit run app_copy_zainab.py`
Report: `cd 5_analysis/report_copy_zainab && pdflatex report_flat_copy_zainab.tex` (twice). Red `TOFILL` marks what the team must fill in.

Setup: `pip install -r requirements.txt`  |  Quick check: `cd 5_analysis && python smoke_test_copy_zainab.py`  |  Demo script: `DEMO_GUIDE.md`
New-network fixes: `5_analysis/mitigation_copy_zainab.py`, results `5_analysis/results_copy_zainab/mitigation_runs.csv`, dashboard page `5_analysis/pages/`.
