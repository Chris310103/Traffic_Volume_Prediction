#!/usr/bin/env bash
# Render final_report.md -> final_report.pdf (pandoc -> HTML -> WeasyPrint). Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
ENV=/mnt/nuwinsshared/sizhe/miniforge3/envs/report/bin
"$ENV/pandoc" final_report.md --standalone --css style.css --resource-path=. \
  --metadata pagetitle="Traffic Volume Prediction: Random Forest vs. XGBoost" -o final_report.html
"$ENV/weasyprint" final_report.html final_report.pdf
echo "wrote $(pwd)/final_report.pdf"
