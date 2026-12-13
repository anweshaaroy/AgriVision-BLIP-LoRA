# LoRA-Fine-Tuned Captioning & VQA for Farmland Stress (AI 512 – Project 3)

BLIP (ViT-B/16, CapFilt-L) is adapted with **LoRA** to caption and answer
questions about visible crop/field stress in **Agriculture-Vision 2021** aerial
tiles. VQA pairs and captions are **auto-generated from the nine anomaly masks**
(double planting, drydown, end-row stress, nutrient deficiency, planter skip,
storm damage, standing water, waterway, weed cluster). The model is evaluated
against the zero-shot BLIP baseline with **dynamic, field-grouped
cross-validation**, and the evaluation also measures **hedging on genuinely
ambiguous cases** and **robustness** to paraphrased questions and perturbed
images.

<!-- RESULTS-START -->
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
<!-- RESULTS-END -->

## Repository layout

```
configs/default.yaml          every hyper-parameter (override with --set key=value)
src/agriblip/
  constants.py                anomaly vocabulary, synonyms, severity/region labels
  config.py                   YAML config loader
  data/annotations.py         per-tile mask statistics (coverage, region, blobs)
  data/qa_generation.py       mask -> VQA pairs (4 question types) + captions, hedged targets
  data/splits.py              stratified pool selection + DYNAMIC field-grouped K-fold CV
  data/images.py              tile loading, BLIP preprocessing, image perturbations
  models/blip_loader.py       original Salesforce BLIP .pth -> transformers BLIP (no HF Hub needed)
  models/lora.py              LoRA presets for BLIP's text encoder/decoder (PEFT)
  models/blip_tasks.py        caption / VQA heads on cached image embeddings, packed cross-attention
  models/embedding_cache.py   frozen-ViT embedding cache (float16 memmap)
  train.py                    LoRA training loops (bf16 autocast, cosine schedule, inner-val selection)
  evaluate.py                 inference + scoring (generation and closed-set ranking)
  eval/metrics.py             BLEU-1..4, ROUGE-L, CIDEr, anomaly-mention F1, VQA accuracies
  eval/hedging.py             verbal + probabilistic hedging metrics (AUROC, ECE)
  pipeline.py                 glue used by the scripts
scripts/
  00_download_data.sh         stream the 21 GB archive, keep labels/masks; fetch BLIP checkpoints
  01_annotation_stats.py      statistics for all 75,278 labelled tiles
  02_select_and_extract.py    CV pool + field-disjoint dev pool; extract only their RGB/NIR tiles
  03_build_qa.py              QA/caption generation (+ statistics over all labelled tiles)
  04_lora_sweep.py            rank / target-module / learning-rate sweep on the dev pool
  05_cross_validate.py        dynamic 3-fold CV: zero-shot vs LoRA, hedging, hard-label ablation, robustness
  06_make_figures.py          figures (report/figures), LaTeX tables/numbers (report/), results/RESULTS.md
  07_predict.py               inference CLI: caption + answers (+ answer distribution) for any image
  08_linear_probe.py          reference: linear probe of the frozen ViT features (dominant anomaly)
  09_caption_decoding.py      caption decoding ablation (beam / beam + no-repeat-3-gram / greedy)
  run_all.sh                  steps 00-06 + LaTeX, in order
notebooks/
  01_data_exploration.ipynb   dataset, masks, generated QA/captions (executed)
  02_results_analysis.ipynb   CV results, hedging, robustness, qualitative examples (executed)
tests/test_pipeline.py        unit tests (QA generation, splits, metrics, packed attention exactness)
results/                      sweep + CV run outputs (metrics JSON, predictions, LoRA adapters, logs)
report/                       LaTeX report (report.tex -> report.pdf)
slides/                       Beamer presentation (slides.tex -> slides.pdf)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/00_download_data.sh      # ~3 GB of masks + 2.3 GB of BLIP checkpoints
```

No GPU or Hugging Face Hub access is needed. The original BLIP checkpoints
(`model_base_caption_capfilt_large.pth`, `model_base_vqa_capfilt_large.pth`)
are converted to `transformers` format on first use. All reported numbers were
produced on a 4-core CPU with AMX-BF16 (bf16 autocast on the text side).

## Running the pipeline

| step | command | what it does | time (4-core CPU) |
|---|---|---|---|
| 1 | `python scripts/01_annotation_stats.py` | coverage / region / blobs for 75,278 tiles | 6 min |
| 2 | `python scripts/02_select_and_extract.py` | 2,400-tile CV pool + 400-tile dev pool (disjoint fields); extract their images | 7 min |
| 3 | `python scripts/03_build_qa.py` | VQA pairs + captions | 1 min |
| 4 | `python scripts/04_lora_sweep.py` | LoRA hyper-parameter sweep (dev pool) | 41 min |
| 5 | `python scripts/05_cross_validate.py` | dynamic 3-fold CV on 1,800 tiles (+ hard-label ablation and robustness on fold 0) | 4.4 h |
| 6 | `python scripts/06_make_figures.py --run results/cv_run_*` | figures, tables, numbers, RESULTS.md | 1 min |
| – | `python scripts/07_predict.py --image tile.jpg --question "..." --vqa-adapter results/cv_run_*/fold0/adapter_lora_vqa` | inference | seconds |

Any config value can be overridden, e.g. `python scripts/05_cross_validate.py --set cv.n_folds=5 lora.r=8`.
An interrupted CV run continues with `--resume results/cv_run_<timestamp>`; finished stages are skipped.

## Key design decisions

* **QA generation from masks.** Coverage inside the valid field area gives
  *presence* (yes/no, balanced), *identification* (largest anomaly),
  *severity* (none / mild < 10 % ≤ moderate < 35 % ≤ severe) and *location*
  (3×3 region of the centroid or "throughout"). Each tile also gets 4 reference
  captions. Every question has one of three training phrasings plus a held-out
  paraphrase that is only used for the robustness test.
* **Ambiguity and hedging.** Severity labels within a factor of 1.2 of a
  threshold, and "main anomaly" questions where the runner-up covers ≥ 1/1.5
  of the winner's area, are flagged *ambiguous*. Their training target is
  hedged ("mild or moderate", "drydown or weed cluster"), and either neighbouring
  label is accepted at test time. Hedging is scored verbally (hedge
  precision/recall on ambiguous vs. clear items) and probabilistically (entropy
  of the ranked severity distribution: AUROC and ECE). A hard-label LoRA is
  trained as an ablation.
* **Outputs of the reported run** (`results/cv_run_20261024-1221/`): `meta.json` (config, split seed,
  fold fingerprints), per-fold metric JSONs, all predictions (`*_vqa_*.csv.gz`, `*_captions.json`),
  the trained LoRA adapters (`fold*/adapter_*`), the robustness results, and `log.txt`.
* **Dynamic cross-validation.** The official train/val split is discarded. Every
  run draws a fresh `StratifiedGroupKFold` split (groups = field id, strata =
  dominant anomaly) from a new random seed, which is logged in `meta.json` and
  never read back. 10 % of each training fold's fields are held out for epoch
  selection. LoRA hyper-parameters are chosen on a separate, field-disjoint
  development pool.
* **LoRA (GeoChat-style).** The ViT is frozen. LoRA goes on the BERT-based text
  encoder/decoder: rank, target modules and learning rate come from the sweep,
  with α = 2r and dropout 0.05. Frozen ViT outputs are cached once per tile.
* **Packed cross-attention.** The questions of several tiles are encoded in one
  call, and each tile's image keys/values are computed once and shared by its
  questions. This is exact (unit-tested) and 2.4–2.7× faster than
  per-question encoding on CPU.

## Team roles (suggested by the brief)

* Data & QA-pair generation lead: `data/`, `scripts/01–03`, zero-shot baseline
* LoRA fine-tuning lead: `models/lora.py`, `train.py`, `scripts/04–05`
* Evaluation & hedging-analysis lead: `eval/`, `evaluate.py`, robustness, `scripts/06`

## References

* J. Li et al., *BLIP: Bootstrapping Language-Image Pre-training*, ICML 2022 — https://github.com/salesforce/BLIP
* E. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
* K. Kuckreja et al., *GeoChat: Grounded Large Vision-Language Model for Remote Sensing*, CVPR 2024
* M. T. Chiu et al., *Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis*, CVPR 2020

The Agriculture-Vision data is subject to its own terms of use and is **not**
redistributed here; `scripts/00_download_data.sh` fetches it from the official bucket.
