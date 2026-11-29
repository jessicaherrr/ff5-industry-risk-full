#!/usr/bin/env bash
# Run the whole project in order. Stops at the first step that fails.
# Usage: source .venv/bin/activate && ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

for step in 00_download_data 01_clean_data 02_preliminary_analysis 03_eda \
            04_pca_fa 05_factor_models 06_clustering 07_summary; do
    echo "==== ${step}.py ===="
    "$PY" "${step}.py"
done
echo "Done. See results/findings.md"
