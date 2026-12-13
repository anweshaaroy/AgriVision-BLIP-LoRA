## Results (3-fold dynamic field-grouped CV, 1,800 tiles, mean ± s.d. over folds; run `cv_run_20261024-1221`)

| | Zero-shot BLIP | BLIP + LoRA |
|---|---|---|
| VQA accuracy (generated answer) | 21.2 ± 0.5 | 64.0 ± 1.0 |
| &nbsp;&nbsp;presence | 53.5 ± 1.1 | 81.4 ± 1.5 |
| &nbsp;&nbsp;identification | 0.0 ± 0.0 | 53.6 ± 2.7 |
| &nbsp;&nbsp;severity | 0.0 ± 0.0 | 57.8 ± 0.9 |
| &nbsp;&nbsp;location | 1.4 ± 0.1 | 45.7 ± 0.1 |
| VQA accuracy (closed-set ranking) | 28.4 ± 0.7 | 64.9 ± 0.5 |
| Caption BLEU-4 | 10.1 ± 0.6 | 38.3 ± 2.1 |
| Caption ROUGE-L | 28.8 ± 0.3 | 61.5 ± 1.0 |
| Caption CIDEr (×100) | 1.4 ± 0.1 | 71.6 ± 11.2 |
| Caption anomaly-mention F1 | 3.7 ± 0.4 | 42.3 ± 2.5 |
| VQA accuracy, held-out paraphrases | 20.1 ± 0.5 | 60.9 ± 0.4 |

* LoRA setting (chosen on the dev pool): r=16, alpha=32, W_q/W_v of self- and cross-attention, LR 1e-3 (2.36M trainable parameters for VQA = 0.65 %).
* Hedging: the hedge-aware VQA model verbally hedges on 0.0/17.2/9.1 % of ambiguous items per fold (clear items: 0.0/3.4/3.5 %); severity ECE 0.527 (zero-shot) vs 0.090 (LoRA); entropy AUROC for ambiguous vs clear 0.60. Hard-label ablation (fold 0): accuracy 67.4 % vs 65.1 % (hedge-aware).
* Robustness (fold 0, 150 tiles): LoRA VQA accuracy 63.3 % clean, mean drop 5.0 points over 6 corruptions (worst: JPEG compression, -8.6).

Full tables: `report/report.pdf`; per-fold metrics and predictions: `results/cv_run_20261024-1221/`; analysis: `notebooks/02_results_analysis.ipynb`.
