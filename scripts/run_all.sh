#!/usr/bin/env bash
# End-to-end pipeline (CPU, ~4 h on a 4-core AMX machine; see README for per-step times).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

bash scripts/00_download_data.sh                 # labels + BLIP checkpoints
$PY scripts/01_annotation_stats.py               # per-tile anomaly statistics (75k tiles, ~6 min)
$PY scripts/02_select_and_extract.py             # choose CV/dev pools, extract their RGB/NIR tiles
$PY scripts/03_build_qa.py                       # auto-generate VQA pairs + captions
$PY scripts/04_lora_sweep.py                     # LoRA rank / target / LR selection on the dev pool
$PY scripts/05_cross_validate.py                 # dynamic 3-fold CV: zero-shot vs LoRA, hedging, robustness
RUN=$(ls -d results/cv_run_* | tail -1)
$PY scripts/06_make_figures.py --run "$RUN"      # figures + LaTeX tables
(cd report && latexmk -pdf -quiet report.tex)
(cd slides && latexmk -pdf -quiet slides.tex)
