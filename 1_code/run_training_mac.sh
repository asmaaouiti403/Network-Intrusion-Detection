#!/bin/bash
# One-command training run for macOS. Usage:  bash run_training_mac.sh full   (or: quick)
set -e
PROFILE="${1:-full}"
cd "$(dirname "$0")"
echo "== 1/4 Python environment =="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch scikit-learn pandas numpy scipy matplotlib jupyter nbconvert ipykernel
echo "== 2/4 Check hardware =="
python -c "import torch,platform;print('torch',torch.__version__,'| Apple GPU (mps):',torch.backends.mps.is_available(),'|',platform.platform())"
echo "== 3/4 Training (profile: $PROFILE) - the notebook downloads the repo and trains all models =="
PROFILE="$PROFILE" jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=7200 \
  Training_Colab_SelfContained_copy_zainab.ipynb --output "Training_DONE_${PROFILE}.ipynb"
echo "== 4/4 Done. Results: =="
ls Network-Intrusion-Detection/copies_zainab/results_laptop_copy_zainab/
