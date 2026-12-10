#!/usr/bin/env bash
# Build final_report.tex -> final_report.pdf (NeurIPS 2025 style). Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build final_report.tex
cp build/final_report.pdf final_report.pdf
echo "wrote $(pwd)/final_report.pdf"
