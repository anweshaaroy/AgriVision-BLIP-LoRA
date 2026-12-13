# AgriVision-BLIP-LoRA: LoRA-Fine-Tuned Captioning & VQA for Farmland Stress

![Course](https://img.shields.io/badge/Course-AI%20512%20%7C%20SAIDE%2C%20IIT%20Ropar-1f6feb)
![Model](https://img.shields.io/badge/Model-BLIP%20(ViT--B%2F16)%20%2B%20LoRA-2ea043)
![Dataset](https://img.shields.io/badge/Dataset-Agriculture--Vision%202021-d29922)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)
![Evaluation](https://img.shields.io/badge/CV-Dynamic%203--Fold%20Field--Grouped-8957e5)

Parameter-efficient adaptation of **BLIP (ViT-B/16, CapFilt-L)** using **LoRA** to caption aerial farmland imagery and answer natural-language questions about visible crop/field stress on **Agriculture-Vision 2021**.

VQA pairs and captions are **auto-generated directly from expert pixel-level anomaly masks** across all nine anomaly classes:
> `double_plant` · `drydown` · `endrow` · `nutrient_deficiency` · `planter_skip` · `storm_damage` · `water` (standing water) · `waterway` · `weed_cluster`

---

## Project Highlights

- **End-to-end mask → language pipeline:** 75,278 labelled Agriculture-Vision 2021 tiles processed into **400,775 VQA pairs** and **290,644 captions** across 4 question types (*presence*, *identification*, *severity*, *location*).
- **Strict dynamic cross-validation:** Discards the official static train/val split and draws a fresh `StratifiedGroupKFold` split (grouped by field ID, stratified by dominant anomaly) every run using a logged random seed.
- **GeoChat-style LoRA adaptation:** Keeps the ViT vision encoder frozen and applies LoRA (`r=16`, `α=32`, `W_q`/`W_v` on self- and cross-attention, `lr=1e-3`) to BLIP's text encoder/decoder (**2.36M trainable VQA parameters — only 0.65%**).
- **Ambiguity & hedging study:** Evaluates both **verbal hedging** on genuinely ambiguous anomaly cases and **probabilistic calibration** (entropy AUROC, severity ECE), with a hard-label ablation.
- **Robustness evaluation:** Measures performance under **held-out paraphrased questions** and **6 image corruptions** (Gaussian noise, blur, JPEG compression, darkening, haze).
- **CPU-friendly engineering:** Frozen-ViT embedding caching (`float16` memmap) + unit-tested **packed cross-attention** (2.4–2.7× faster per-tile multi-question encoding). No GPU or Hugging Face Hub access required.

---

<!-- RESULTS-START -->
## Main Results

### 3-Fold Dynamic Field-Grouped Cross-Validation
Evaluated on **1,800 tiles** (3 folds × 600 field-disjoint test tiles, mean ± s.d.; run `cv_run_20261024-1221`, split seed `604022635`).

| Metric | Zero-shot BLIP | BLIP + LoRA | Δ Gain |
|---|---:|---:|---:|
| **VQA accuracy (generated)** | 21.2 ± 0.5 | **64.0 ± 1.0** | **+42.8** |
| &nbsp;&nbsp;↳ *presence* (yes/no) | 53.5 ± 1.1 | **81.4 ± 1.5** | +27.9 |
| &nbsp;&nbsp;↳ *identification* | 0.0 ± 0.0 | **53.6 ± 2.7** | +53.6 |
| &nbsp;&nbsp;↳ *severity* | 0.0 ± 0.0 | **57.8 ± 0.9** | +57.8 |
| &nbsp;&nbsp;↳ *location* | 1.4 ± 0.1 | **45.7 ± 0.1** | +44.3 |
| **VQA accuracy (closed-set ranking)** | 28.4 ± 0.7 | **64.9 ± 0.5** | **+36.5** |
| **VQA accuracy (held-out paraphrases)** | 20.1 ± 0.5 | **60.9 ± 0.4** | **+40.8** |
| **Caption BLEU-4** | 10.1 ± 0.6 | **38.3 ± 2.1** | **+28.2** |
| **Caption ROUGE-L** | 28.8 ± 0.3 | **61.5 ± 1.0** | **+32.7** |
| **Caption CIDEr (×100)** | 1.4 ± 0.1 | **71.6 ± 11.2** | **+70.2** |
| **Caption anomaly-mention F1** | 3.7 ± 0.4 | **42.3 ± 2.5** | **+38.6** |

### LoRA Hyperparameter Sweep (Field-Disjoint Dev Pool)
Zero-shot dev-val VQA accuracy: **19.6%** (287 train / 113 val tiles; 1,584 / 634 QA pairs).

| Configuration | Trainable Params | Gen Acc (%) | Rank Acc (%) | Val Loss |
|---|---:|---:|---:|---:|
| `r=4, q/v self+cross, lr=2e-4` | 589,824 | 30.9 | 31.1 | 1.7624 |
| `r=16, q/v self+cross, lr=5e-5` | 2,359,296 | 30.1 | 31.1 | 2.3612 |
| `r=16, q/v self only, lr=2e-4` | 1,179,648 | 33.4 | 33.8 | 1.3970 |
| `r=16, q/v self+cross, lr=2e-4` | 2,359,296 | 34.7 | 34.2 | 1.1072 |
| `r=16, all linear, lr=2e-4` | 7,667,712 | 36.1 | 36.0 | 0.8977 |
| `r=64, q/v self+cross, lr=2e-4` | 9,437,184 | 36.6 | 36.6 | 0.8960 |
| **`r=16, q/v self+cross, lr=1e-3` (selected)** | **2,359,296** | **39.7** | **39.9** | **0.8702** |

### Hedging & Calibration
- **Verbal hedging (per fold):** The hedge-aware VQA model verbally hedges on **0.0% / 17.2% / 9.1%** of ambiguous items (vs. **0.0% / 3.4% / 3.5%** on clear items).
- **Severity calibration (ECE):** Improves dramatically from **0.527** (zero-shot) to **0.090** (LoRA).
- **Entropy AUROC** (ambiguous vs. clear): **0.60**.
- **Hard-label ablation (fold 0):** **67.4%** (hard-label) vs. **65.1%** (hedge-aware).

### Image Robustness (Fold 0, 150 tiles / 802 QA pairs)

| Condition | Zero-shot VQA (%) | LoRA VQA (%) | LoRA Δ vs. Clean | LoRA Caption BLEU-4 |
|---|---:|---:|---:|---:|
| Clean | 22.4 | **63.3** | — | 35.8 |
| Gaussian noise (`σ=0.05`) | 21.7 | 60.5 | −2.9 | 36.0 |
| Gaussian noise (`σ=0.10`) | 21.6 | 56.6 | −6.7 | 35.5 |
| Gaussian blur (`r=2`) | 21.8 | 60.6 | −2.7 | 35.8 |
| Darkening (`×0.6`) | 21.6 | 60.1 | −3.2 | 35.4 |
| Haze (`0.4`) | 21.4 | 57.2 | −6.1 | 34.6 |
| JPEG compression (`q=10`) | 21.1 | 54.7 | −8.6 | 35.1 |

> Mean LoRA VQA drop across all 6 corruptions: **−5.0 points** (worst: JPEG compression, −8.6).  
> Detailed per-fold metrics, predictions, and adapters: [`results/cv_run_20261024-1221/`](results/cv_run_20261024-1221/) · Analysis: [`notebooks/02_results_analysis.ipynb`](notebooks/02_results_analysis.ipynb) · Summary: [`results/RESULTS.md`](results/RESULTS.md)
<!-- RESULTS-END -->

---

## Repository Structure

```text
configs/
  default.yaml                  All hyperparameters (override via --set key=value)
src/agriblip/
  constants.py                  Anomaly vocabulary, synonyms, severity & region labels
  config.py                     YAML config loader
  data/
    annotations.py              Per-tile mask statistics (coverage, region, blobs)
    qa_generation.py            Mask -> VQA pairs (4 types) + captions + hedged targets
    splits.py                   Stratified pool selection & dynamic field-grouped K-fold CV
    images.py                   Tile loading, BLIP preprocessing, image perturbations
  models/
    blip_loader.py              Original Salesforce BLIP .pth -> transformers BLIP
    lora.py                     LoRA presets for BLIP text encoder/decoder (PEFT)
    blip_tasks.py               Caption/VQA heads on cached embeddings, packed cross-attn
    embedding_cache.py          Frozen-ViT embedding cache (float16 memmap)
  eval/
    metrics.py                  BLEU-1..4, ROUGE-L, CIDEr, anomaly-mention F1, VQA acc
    hedging.py                  Verbal + probabilistic hedging metrics (AUROC, ECE)
  train.py                      LoRA training loops (bf16 autocast, cosine schedule)
  evaluate.py                   Inference & scoring (generation + closed-set ranking)
  pipeline.py                   Shared glue used by CLI scripts
scripts/
  00_download_data.sh           Stream Agriculture-Vision masks + fetch BLIP checkpoints
  01_annotation_stats.py        Mask stats for all 75,278 labelled tiles
  02_select_and_extract.py      Extract CV pool (2,400 tiles) & disjoint dev pool (400 tiles)
  03_build_qa.py                Auto-generate QA pairs & reference captions
  04_lora_sweep.py              LoRA rank / target-module / LR sweep on dev pool
  05_cross_validate.py          Dynamic 3-fold CV: ZS vs LoRA, hedging, ablation, robustness
  06_make_figures.py            Generate figures, LaTeX tables, numbers, and RESULTS.md
  07_predict.py                 Inference CLI for single-tile captioning & VQA
  08_linear_probe.py            Linear-probe reference on frozen ViT features
  09_caption_decoding.py        Caption decoding ablation (beam / no-repeat-3-gram / greedy)
  run_all.sh                    End-to-end runner
notebooks/
  01_data_exploration.ipynb     Dataset, masks, and generated QA/captions (executed)
  02_results_analysis.ipynb     CV results, hedging, robustness, examples (executed)
tests/
  test_pipeline.py              Unit tests (QA generation, splits, metrics, packed attention)
results/
  RESULTS.md                    Compact summary table
  qa_dataset_stats.json         Full 75,278-tile QA/caption statistics
  lora_sweep/                   Dev-pool sweep logs & metrics
  linear_probe_vqa_*.json       Frozen-ViT linear probe baselines
  cv_run_20261024-1221/         Full 3-fold CV outputs, logs, audit, & LoRA adapters
```

---

## Setup & Installation

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/00_download_data.sh # ~3 GB masks/labels + ~2.3 GB BLIP checkpoints
```

> **Note:** Raw datasets (`data/`) and pretrained BLIP checkpoints (`checkpoints/`) are excluded from Git via `.gitignore`. `scripts/00_download_data.sh` streams only the required labels, boundaries, and masks from the official Agriculture-Vision 2021 S3 bucket and downloads the original Salesforce BLIP weights + `bert-base-uncased` vocabulary.

---

## Running the Pipeline

| Step | Command | Purpose | Approx. Time (4-core CPU) |
|---|---|---|---:|
| 1 | `python scripts/01_annotation_stats.py` | Coverage, region & blob stats (75,278 tiles) | 6 min |
| 2 | `python scripts/02_select_and_extract.py` | Field-disjoint CV pool (2,400) + dev pool (400) | 7 min |
| 3 | `python scripts/03_build_qa.py` | Generate VQA pairs & reference captions | 1 min |
| 4 | `python scripts/04_lora_sweep.py` | LoRA hyperparameter sweep on dev pool | 41 min |
| 5 | `python scripts/05_cross_validate.py` | Dynamic 3-fold CV + ablation + robustness | 4.4 h |
| 6 | `python scripts/06_make_figures.py --run results/cv_run_*` | Generate figures, tables & `RESULTS.md` | 1 min |
| — | `pytest tests/test_pipeline.py` | Run unit tests | seconds |

### Single-Image Inference CLI

```bash
python scripts/07_predict.py \
  --image path/to/tile.jpg \
  --question "Is there standing water in this field?" \
  --vqa-adapter results/cv_run_20261024-1221/fold0/adapter_lora_vqa
```

Any hyperparameter can be overridden via `--set`, e.g.:
```bash
python scripts/05_cross_validate.py --set cv.n_folds=5 lora.r=8
```
Interrupted runs can be resumed cleanly with `--resume results/cv_run_<timestamp>`.

---

## Key Design Decisions

1. **Mask-to-Language QA Generation:** Valid-area coverage produces four balanced question types — *presence* (yes/no), *identification* (dominant anomaly), *severity* (`none` / `mild` < 10% ≤ `moderate` < 35% ≤ `severe`), and *location* (3×3 centroid grid or `throughout`). Each tile receives 4 reference captions, and every question includes 3 training phrasings plus 1 held-out paraphrase for robustness testing.
2. **Ambiguity & Hedging:** Severity values within a factor of `1.2×` of a boundary, and identification questions where the runner-up covers `≥ 1/1.5` of the winner's area, are marked *ambiguous*. Training uses hedged targets (e.g., `"mild or moderate"`), while evaluation tracks both verbal hedging precision/recall and probabilistic uncertainty (entropy AUROC & severity ECE).
3. **Dynamic Field-Grouped Cross-Validation:** Official splits are discarded. Every run generates a fresh `StratifiedGroupKFold` split grouped by field ID and stratified by dominant anomaly (`seed` logged in `meta.json`). Hyperparameters are tuned exclusively on a separate field-disjoint dev pool, and 10% of each training fold's fields are held out for epoch selection.
4. **Packed Cross-Attention:** Encodes multiple questions per tile in a single pass while sharing cached image keys/values across questions — numerically exact (unit-tested) and **2.4–2.7× faster** on CPU.

---

## References

- J. Li et al., *"BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation"*, ICML 2022 — [arXiv:2201.12086](https://arxiv.org/abs/2201.12086) · [GitHub](https://github.com/salesforce/BLIP)
- E. Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models"*, ICLR 2022 — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) · [GitHub](https://github.com/microsoft/LoRA)
- K. Kuckreja et al., *"GeoChat: Grounded Large Vision-Language Model for Remote Sensing"*, CVPR 2024 — [arXiv:2311.15826](https://arxiv.org/abs/2311.15826) · [GitHub](https://github.com/mbzuai-oryx/GeoChat)
- M. T. Chiu et al., *"Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis"*, CVPR 2020 — [arXiv:2001.01306](https://arxiv.org/abs/2001.01306) · [GitHub](https://github.com/SHI-Labs/Agriculture-Vision)

The **Agriculture-Vision 2021** dataset is subject to its own [terms of use](https://www.agriculture-vision.com) and is **not** redistributed in this repository.
