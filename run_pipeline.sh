#!/usr/bin/env bash
# download -> clean -> features -> train/evaluate -> charts and findings
set -e
cd "$(dirname "$0")"
python src/download.py
python src/clean.py
python src/features.py
(cd src && python train.py)
python src/analysis.py
