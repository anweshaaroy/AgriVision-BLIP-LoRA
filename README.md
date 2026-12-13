# AgriVision-BLIP-LoRA

**LoRA-Fine-Tuned Image Captioning & Visual Question Answering (VQA) for Aerial Farmland Stress Analysis**

![Model](https://img.shields.io/badge/Model-BLIP%20(ViT--B%2F16)%20%2B%20LoRA-2ea043)
![Dataset](https://img.shields.io/badge/Dataset-Agriculture--Vision%202021-d29922)
![Task](https://img.shields.io/badge/Task-Captioning%20%26%20VQA-1f6feb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)
![Evaluation](https://img.shields.io/badge/CV-Dynamic%203--Fold%20Field--Grouped-8957e5)

`AgriVision-BLIP-LoRA` adapts a lightweight pretrained Vision-Language Model (**BLIP**, ViT-B/16, CapFilt-L) using **Low-Rank Adaptation (LoRA)** to describe and answer natural-language questions about visible crop and field stress in aerial farmland imagery from **Agriculture-Vision 2021**.

Because general-purpose BLIP is pretrained on web-scale COCO-style images with no remote-sensing or agricultural grounding, this project follows the **GeoChat** adaptation recipe—freezing the vision backbone and fine-tuning lightweight LoRA adapters on the language side—to specialize BLIP for aerial crop-stress reasoning **without requiring a GPU or Hugging Face Hub access**.

---

## Table of Contents

- [Project Overview & Key Contributions](#project-overview--key-contributions)
- [Dataset & Pretrained Model Sources](#dataset--pretrained-model-sources)
- [Task Formulation: Masks to VQA & Captions](#task-formulation-masks-to-vqa--captions)
- [Methodology](#methodology)
- [Experimental Results](#experimental-results)
- [Repository Structure](#repository-structure)
- [Setup & Running the Pipeline](#setup--running-the-pipeline)
- [Single-Image Inference](#single-image-inference)
- [References & Acknowledgements](#references--acknowledgements)

---

## Project Overview & Key Contributions

- **Zero-Shot Baseline vs. LoRA Adaptation:** Reproduces the zero-shot BLIP baseline before fine-tuning, then boosts generated VQA accuracy from **21.2% → 64.0%** (+42.8 points) and caption CIDEr (×100) from **1.4 → 71.6** by training only **0.65%** of VQA parameters (**2.36M** trainable weights).
- **Automated Mask-to-Language Pipeline:** Converts pixel-level anomaly masks from **75,278 labelled tiles** into **400,775 VQA pairs** and **290,644 reference captions** across all 9 agricultural anomaly classes.
- **Ambiguity & Hedging Analysis:** Explicitly identifies borderline cases (near severity thresholds or competing dominant anomalies) and evaluates both **verbal hedging** and **probabilistic uncertainty** (entropy AUROC, severity ECE), alongside a hard-label ablation.
- **Robustness Testing:** Evaluates generalization to **held-out paraphrased questions** and **6 visual corruptions** (Gaussian noise, blur, JPEG compression, darkening, haze).
- **Leakage-Free Dynamic Cross-Validation:** Discards the official static train/val split and generates a fresh **field-grouped, anomaly-stratified K-fold CV split** every run with a logged random seed.
- **CPU-Optimized Engineering:** Caches frozen ViT embeddings (`float16` memmap) and implements unit-tested **packed cross-attention** for a **2.4–2.7×** speedup on CPU.

---

## Dataset & Pretrained Model Sources

Large raw datasets and pretrained model weights are **not** stored in this repository (excluded via `.gitignore`). Every external asset is publicly available and fetched automatically by [`scripts/00_download_data.sh`](scripts/00_download_data.sh).

### 1. Aerial Farmland Dataset — Agriculture-Vision 2021
Agriculture-Vision contains **94,986 aerial farmland RGB+NIR images** annotated with nine crop/field anomaly types (`train`, `val`, and unlabelled `test` splits). In this project, all **75,278 labelled tiles** (`train` + `val`) are analysed to build annotation statistics, and a field-disjoint **CV pool (2,400 tiles)** + **development pool (400 tiles)** are extracted for training and evaluation.

| Resource | Details & Link |
|---|---|
| **Official Website** | https://www.agriculture-vision.com *(terms of use apply)* |
| **GitHub Repository** | https://github.com/SHI-Labs/Agriculture-Vision |
| **Research Paper** | Chiu et al., CVPR 2020 — [arXiv:2001.01306](https://arxiv.org/abs/2001.01306) |
| **Direct Archive (S3, ~21 GB)** | `https://intelinair-data-releases.s3.amazonaws.com/agriculture-vision/cvpr_challenge_2021/supervised/Agriculture-Vision-2021.tar.gz` |

> **Storage Tip:** `scripts/00_download_data.sh` *streams* the 21 GB `.tar.gz` archive and extracts only the `labels/`, `masks/`, and `boundaries/` folders for `train` and `val` (**~3 GB on disk**). RGB/NIR images are later extracted only for the selected pool tiles by `scripts/02_select_and_extract.py`.

### 2. Pretrained BLIP Checkpoints & Tokenizer
The original Salesforce BLIP weights and BERT vocabulary are downloaded directly and converted into Hugging Face `transformers` format on first use (`src/agriblip/models/blip_loader.py`)—no Hugging Face Hub login is needed.

| File | Purpose | Size | Direct Download URL |
|---|---|---:|---|
| `model_base_caption_capfilt_large.pth` | Base BLIP ViT-B/16 captioning model | ~0.9 GB | `https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_caption_capfilt_large.pth` |
| `model_base_vqa_capfilt_large.pth` | Base BLIP ViT-B/16 VQA model | ~1.4 GB | `https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth` |
| `bert-base-uncased-vocab.txt` | Text tokenizer vocabulary | <1 MB | `https://s3.amazonaws.com/models.huggingface.co/bert/bert-base-uncased-vocab.txt` |

### 3. Nine Agricultural Anomaly Classes
`double_plant` · `drydown` · `endrow` · `nutrient_deficiency` · `planter_skip` · `storm_damage` · `water` *(standing water)* · `waterway` · `weed_cluster`

---

## Task Formulation: Masks to VQA & Captions

For every tile, pixel coverage inside the valid field mask determines anomaly presence, severity, dominant stress, and spatial centroid (`src/agriblip/data/annotations.py` and `src/agriblip/data/qa_generation.py`):

| Question Type | Example Question | Answer Space / Rule |
|---|---|---|
| **Presence** | *"Is there standing water in this field?"* | Balanced `yes` / `no` |
| **Identification** | *"What is the main anomaly visible in this tile?"* | Largest-area anomaly class |
| **Severity** | *"How severe is the drydown in this field?"* | `none` · `mild` (< 10%) · `moderate` (10–35%) · `severe` (≥ 35%) |
| **Location** | *"Where in the tile is the weed cluster located?"* | 3×3 centroid grid region (e.g., `top-left`) or `throughout` |

- **Captions:** Each tile is paired with **4 structured reference captions** describing visible anomalies, coverage severity, and spatial layout.
- **Paraphrase Robustness:** Every question has **3 training phrasings** plus **1 held-out paraphrase** used strictly at evaluation time.
- **Ambiguity Flagging:**
  - *Severity* labels within a factor of **`1.2×`** of a threshold (10% or 35%).
  - *Identification* labels where the runner-up anomaly covers **`≥ 1 / 1.5` (66.7%)** of the dominant anomaly's area.
  - Ambiguous training targets are **hedged** (e.g., `"mild or moderate"`, `"drydown or weed cluster"`), and either neighbouring label is accepted during evaluation.

---

## Methodology

1. **Model & LoRA Strategy (GeoChat-Style):**
   - The **ViT-B/16 image encoder** is kept completely frozen.
   - **LoRA** adapters are injected into BLIP's BERT-based text encoder/decoder.
   - Based on the field-disjoint dev-pool sweep, the selected configuration is: **`r = 16`, `α = 32`, `dropout = 0.05`**, targeting **`W_q` and `W_v`** in both **self-attention and cross-attention**, trained with **`lr = 1e-3`** (cosine schedule, `bf16` autocast, label smoothing `0.1`).
2. **Dynamic Field-Grouped Cross-Validation:**
   - The official Agriculture-Vision split is discarded.
   - Each run draws a fresh **`StratifiedGroupKFold`** split (`n_folds = 3`, `1,800` tiles, groups = field ID, strata = dominant anomaly) from a fresh random seed logged in `meta.json`.
   - Hyperparameters are tuned exclusively on a separate **400-tile field-disjoint dev pool**.
   - `10%` of each training fold's fields are held out for inner-validation epoch selection.
3. **Packed Cross-Attention:**
   - Multiple questions belonging to the same tile are encoded in a single batched call while sharing cached ViT image keys/values. This is numerically exact (verified in `tests/test_pipeline.py`) and **2.4–2.7× faster** on CPU.

---

## Experimental Results

<!-- RESULTS-START -->
### 1. Main Comparison — 3-Fold Dynamic Field-Grouped CV
Evaluated on **1,800 tiles** (600 field-disjoint test tiles / 281 fields per fold; mean ± s.d.; run `cv_run_20261024-1221`, split seed `604022635`).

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

### 2. LoRA Hyperparameter Sweep (Field-Disjoint Dev Pool)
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

### 3. Hedging & Uncertainty Calibration
- **Verbal hedging rate (per fold):** The hedge-aware VQA model hedges on **0.0% / 17.2% / 9.1%** of ambiguous items (vs. **0.0% / 3.4% / 3.5%** on clear items).
- **Severity calibration (ECE):** Improves from **0.527** (zero-shot) to **0.090** (LoRA).
- **Entropy AUROC** (ambiguous vs. clear): **0.60**.
- **Hard-label ablation (fold 0):** **67.4%** (hard-label) vs. **65.1%** (hedge-aware).

### 4. Robustness to Image Corruptions (Fold 0, 150 tiles / 802 QA pairs)

| Condition | Zero-shot VQA (%) | LoRA VQA (%) | LoRA Δ vs. Clean | LoRA Caption BLEU-4 |
|---|---:|---:|---:|---:|
| Clean | 22.4 | **63.3** | — | 35.8 |
| Gaussian noise (`σ = 0.05`) | 21.7 | 60.5 | −2.9 | 36.0 |
| Gaussian noise (`σ = 0.10`) | 21.6 | 56.6 | −6.7 | 35.5 |
| Gaussian blur (`r = 2`) | 21.8 | 60.6 | −2.7 | 35.8 |
| Darkening (`×0.6`) | 21.6 | 60.1 | −3.2 | 35.4 |
| Haze (`0.4`) | 21.4 | 57.2 | −6.1 | 34.6 |
| JPEG compression (`q = 10`) | 21.1 | 54.7 | −8.6 | 35.1 |

> Mean LoRA VQA drop over all 6 corruptions: **−5.0 points** (worst: JPEG compression, −8.6).  
> Explore full outputs in [`results/cv_run_20261024-1221/`](results/cv_run_20261024-1221/), [`results/RESULTS.md`](results/RESULTS.md), and [`notebooks/02_results_analysis.ipynb`](notebooks/02_results_analysis.ipynb).
<!-- RESULTS-END -->

---

## Repository Structure

```text
AgriVision-BLIP-LoRA/
├── configs/
│   └── default.yaml                All hyperparameters (override via --set key=value)
├── src/agriblip/
│   ├── constants.py                Anomaly vocabulary, synonyms, severity & region labels
│   ├── config.py                   YAML config loader
│   ├── data/
│   │   ├── annotations.py          Per-tile mask statistics (coverage, region, blobs)
│   │   ├── qa_generation.py        Mask -> VQA pairs (4 types) + captions + hedged targets
│   │   ├── splits.py               Stratified pool selection & dynamic field-grouped CV
│   │   └── images.py               Tile loading, BLIP preprocessing, image perturbations
│   ├── models/
│   │   ├── blip_loader.py          Salesforce BLIP .pth -> transformers BLIP converter
│   │   ├── lora.py                 LoRA presets for BLIP text encoder/decoder (PEFT)
│   │   ├── blip_tasks.py           Caption/VQA heads & packed cross-attention
│   │   └── embedding_cache.py      Frozen-ViT embedding cache (float16 memmap)
│   ├── eval/
│   │   ├── metrics.py              BLEU-1..4, ROUGE-L, CIDEr, mention F1, VQA accuracy
│   │   └── hedging.py              Verbal + probabilistic hedging metrics (AUROC, ECE)
│   ├── train.py                    LoRA training loops (bf16 autocast, cosine schedule)
│   ├── evaluate.py                 Inference & scoring (generation + closed-set ranking)
│   └── pipeline.py                 Shared helper utilities for scripts
├── scripts/
│   ├── 00_download_data.sh         Stream Agriculture-Vision masks + BLIP checkpoints
│   ├── 01_annotation_stats.py      Mask statistics for all 75,278 labelled tiles
│   ├── 02_select_and_extract.py    Build CV (2,400) & dev (400) pools; extract images
│   ├── 03_build_qa.py              Auto-generate QA pairs & reference captions
│   ├── 04_lora_sweep.py            LoRA rank / target-module / LR sweep
│   ├── 05_cross_validate.py        Dynamic 3-fold CV, hedging, ablation, robustness
│   ├── 06_make_figures.py          Generate figures, tables, & RESULTS.md
│   ├── 07_predict.py               Single-image captioning & VQA CLI
│   ├── 08_linear_probe.py          Frozen-ViT linear probe reference
│   ├── 09_caption_decoding.py      Caption decoding ablation (beam / greedy)
│   └── run_all.sh                  End-to-end execution script
├── notebooks/
│   ├── 01_data_exploration.ipynb   Dataset exploration & generated QA/captions (executed)
│   └── 02_results_analysis.ipynb   CV results, hedging, robustness & examples (executed)
├── tests/
│   └── test_pipeline.py            Unit tests (QA gen, splits, metrics, packed attn)
├── results/
│   ├── RESULTS.md                  Compact results summary
│   ├── qa_dataset_stats.json       Full 75,278-tile QA/caption dataset stats
│   ├── lora_sweep/                 Dev-pool sweep logs & metrics JSON
│   ├── linear_probe_vqa_*.json     Frozen-ViT linear probe reference results
│   └── cv_run_20261024-1221/       Per-fold metrics, logs, audit, & LoRA adapters
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup & Running the Pipeline

### 1. Environment & Data Setup

```bash
git clone https://github.com/anweshaaroy/AgriVision-BLIP-LoRA.git
cd AgriVision-BLIP-LoRA

python -m venv .venv
source .venv/bin/activate         # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

bash scripts/00_download_data.sh  # Downloads ~3 GB masks/labels + ~2.3 GB BLIP weights
```

### 2. Full Reproduction Steps

| Step | Command | Description | Time (4-core CPU) |
|---|---|---|---:|
| 1 | `python scripts/01_annotation_stats.py` | Mask coverage, region & blob stats (75,278 tiles) | 6 min |
| 2 | `python scripts/02_select_and_extract.py` | Select disjoint CV (2,400) & dev (400) pools; extract tiles | 7 min |
| 3 | `python scripts/03_build_qa.py` | Build VQA pairs & reference captions | 1 min |
| 4 | `python scripts/04_lora_sweep.py` | LoRA hyperparameter sweep on dev pool | 41 min |
| 5 | `python scripts/05_cross_validate.py` | Dynamic 3-fold CV + ablation + robustness | 4.4 h |
| 6 | `python scripts/06_make_figures.py --run results/cv_run_*` | Generate plots, tables & `RESULTS.md` | 1 min |
| — | `pytest tests/test_pipeline.py` | Run unit tests | seconds |

Override any hyperparameter from `configs/default.yaml` using `--set`:
```bash
python scripts/05_cross_validate.py --set cv.n_folds=5 lora.r=8
```
Resume an interrupted CV run with:
```bash
python scripts/05_cross_validate.py --resume results/cv_run_<timestamp>
```

---

## Single-Image Inference

Run the fine-tuned LoRA adapter on any aerial farmland tile:

```bash
python scripts/07_predict.py \
  --image path/to/tile.jpg \
  --question "Is there standing water in this field?" \
  --vqa-adapter results/cv_run_20261024-1221/fold0/adapter_lora_vqa
```

---

## References & Acknowledgements

1. **BLIP** — J. Li, D. Li, C. Xiong, S. Hoi, *"BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation"*, ICML 2022. [arXiv:2201.12086](https://arxiv.org/abs/2201.12086) · [Code](https://github.com/salesforce/BLIP)
2. **LoRA** — E. J. Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models"*, ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) · [Code](https://github.com/microsoft/LoRA)
3. **GeoChat** — K. Kuckreja et al., *"GeoChat: Grounded Large Vision-Language Model for Remote Sensing"*, CVPR 2024. [arXiv:2311.15826](https://arxiv.org/abs/2311.15826) · [Code](https://github.com/mbzuai-oryx/GeoChat)
4. **Agriculture-Vision** — M. T. Chiu et al., *"Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis"*, CVPR 2020. [arXiv:2001.01306](https://arxiv.org/abs/2001.01306) · [Code](https://github.com/SHI-Labs/Agriculture-Vision)

The **Agriculture-Vision 2021** dataset is subject to its own [terms of use](https://www.agriculture-vision.com) and is **not** redistributed in this repository.
