#!/usr/bin/env bash
# Run from the folder that contains this script. Adds work on a NEW BRANCH of the team repo (main is not touched).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$(mktemp -d)"
git clone https://github.com/asmaaouiti403/Network-Intrusion-Detection.git repo && cd repo
git checkout -b zainab-analysis
cp -R "$HERE"/5_analysis "$HERE"/README.md "$HERE"/DEMO_GUIDE.md "$HERE"/requirements.txt "$HERE"/.gitignore .
cp "$HERE"/1_code/* 1_code/
git add -A && git status --short | head -40
git commit -m "Add analysis (models, experiments, mitigations, dashboard, report), demo guide, requirements; fix notebook paths for the organised layout"
git push -u origin zainab-analysis
echo "Done. Open the repo on GitHub -> 'Compare & pull request' and merge when the team agrees."
