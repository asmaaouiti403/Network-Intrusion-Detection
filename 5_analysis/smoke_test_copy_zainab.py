"""Fast check (<1 min, CPU): python smoke_test_copy_zainab.py   -> prints OK lines, exits non-zero on failure."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "4_project_repo"))
from src import data as D
from models_copy_zainab import FTTransformer, AutoEncoder

def n(m): return sum(p.numel() for p in m.parameters())

feats = json.load(open(HERE.parent / "4_project_repo/data/processed/features.json"))
assert len(feats["all"]) == 41 and len(feats["no_ports"]) == 39 and len(feats["no_ports_ttl"]) == 37; print("OK feature sets 41/39/37")
x = torch.randn(8, 41)
ft = FTTransformer(41); assert ft(x).numel() == 8 and n(ft) == 19841; print("OK FT-Transformer 19,841 params")
ae = AutoEncoder(41); assert ae(x).shape == x.shape and n(ae) == 4049; print("OK Autoencoder 4,049 params")
for f in ["main_results.csv", "mitigation_runs.csv", "ablation_table.csv", "domain_classifier.csv"]:
    assert len(pd.read_csv(HERE / "results_copy_zainab" / f)) > 0, f
print("OK result tables present")
for k in ["unsw", "cse"]:
    z = np.load(HERE.parent / f"4_project_repo/data/processed/{k}.npz"); assert len(z.files) > 0
print("OK processed data loads"); print("ALL OK")
