# TIGERS: Tumor Intelligence Grading and Evaluation Risk Score

## Overview

TIGERS (Tumor Intelligence Grading and Evaluation Risk Score) is a computational pathology-based prognostic biomarker for resected pancreatic ductal adenocarcinoma (PDAC). It uses routine H&E-stained whole-slide images to extract quantitative features spanning tumor burden, glandular architecture, nuclear morphology, chromatin texture, and tumor-stroma spatial topology, generating a locked nine-feature risk score that stratifies postoperative survival.


## Methodological Foundation

The feature extraction and spatial analysis components of TIGERS are adapted from the **sc-MTOP** (Single-cell Morphological and Topological) framework:

> Zhao S, Chen DP, Fu T, et al. Single-cell morphological and topological atlas reveals the ecosystem diversity of human breast cancer. *Nat Commun*. 2023;14:6796. PMID: 37880211

The TIGERS project extends this framework to PDAC-specific prognostic modeling through:
- Disease-specific feature selection (577 candidates → 374 after correlation/multicollinearity filtering → 9 locked features via LASSO-Cox at λ = 0.05084)
- Locked risk threshold (cutoff = 1.8) validated across multiple cohorts
- Evaluation in a prospectively accrued external cohort with subsequent offline TIGERS evaluation

## Pipeline Architecture

TIGERS is a six-step inference pipeline. A preprocessing module (color normalization + QC) is provided separately and should be run before step 1.

### Preprocessing — Color Normalization and Quality Control (`preprocessing/`)

Before WSI analysis, each slide undergoes:
- **Color normalization** (`preprocessing/color_normalization.py`) — **Reinhard** H&E stain normalization (statistical color transfer in CIELAB space) applied to all WSIs across all cohorts before feature extraction, to reduce inter-scanner and inter-site variability
- **Quality control** (`preprocessing/quality_control.py`) — automated checks for tissue folds, suboptimal staining, and insufficient tumor content

In the prospectively accrued external cohort (Test 5), slides underwent the same automated QC before scoring; slides failing QC are excluded.

### Step 1 — Tumor/Stroma Segmentation

Tissue-level segmentation of tumor and stromal regions is performed using a DeepLab v3+ model fine-tuned on PDAC H&E slides. See `F2_TumorSegment/` for code and instructions.

**Model weights.** The two fine-tuned DeepLab v3+ checkpoints
(`logtumor1129/best_epoch_weights.pth`, `logstroma1122/best_epoch_weights.pth`)
are **not committed to this repository** because of file size. They are
available from **[Google Drive](https://drive.google.com/drive/folders/1Ar7SCcvsiS5GBpRB1lAM4RNUQ7rfV0Vs?usp=drive_link)**
or from the corresponding authors on request. After downloading, place them at
`deeplabv3-plus-pytorch-main/logtumor1129/` and `.../logstroma1122/`
respectively. The HoVer-Net weights used in Step 2 (PanNuke, `hovernet_fast_pannuke_type_tf2pytorch.tar`)
are downloaded from the sc-MTOP release (see Step 2).

### Step 2 — Nuclear Segmentation and Classification (`F1_CellSegment.py`)

<a id="hovernet"></a>
This step employs [HoVer-Net](https://github.com/vqdang/hover_net) for simultaneous nuclear segmentation and classification. The `Hover/` directory is cloned from the official HoVer-Net implementation. The model is pre-trained on the PanNuke dataset.

**Input:** WSI files (`.ndpi` or other formats supported by OpenSlide)  
**Output:** `.json` file with nuclear segmentation and classification per sample

Download the pre-trained HoVer-Net model:
```
wget --no-check-certificate --content-disposition -P ./Hover https://github.com/fuscc-deep-path/sc_MTOP/releases/download/Demo/hovernet_fast_pannuke_type_tf2pytorch.tar
```

### Step 3 — Feature Extraction (`F3_FeatureExtract.py`)

Extracts 577 predefined morphological, texture, and topological features for tumor, inflammatory, and stromal cells.

**Input:** WSI files, `.json` files from Step 2, and (optionally) an `.xml` ROI annotation file from [ImageScope](https://www.leicabiosystems.com/digital-pathology/manage/aperio-imagescope/)  
**Output:** Per-sample folder with `.csv` files (cell-level features and edge information for each cell type)

### Step 4 — Slide-Level Feature Aggregation (`F5_AggregateFeatures.py`)

The per-cell feature tables from Step 3 are aggregated into a fixed-length slide-level feature vector. For every per-cell feature (`Morph_*`, `Texture_*`, `Graph_*`) and every cell type (tumor / inflammatory / stroma) a set of distribution statistics (mean, std, median, IQR, skewness, kurtosis, p10, p90, min, max) is computed, together with per-type cell counts and fractions. Column aliases matching the locked model's exact `column` headers are added automatically so the output can be fed directly to Step 5 without renaming.

**Input:** Per-sample feature folders from Step 3  
**Output:** `slide_features.csv` — one row per sample

### Step 5 — TIGERS Scoring (`F6_TIGERSScore.py`)

The locked nine-feature LASSO-Cox model computes the TIGERS risk score from the slide-level features and classifies patients as low-risk (score < 1.8) or high-risk (score ≥ 1.8). The complete locked model — the nine feature names, their exact input column headers, and the LASSO coefficients (transcribed from Table 2 of the manuscript) — is provided in [`tigers_model/locked_coefficients.json`](tigers_model/locked_coefficients.json). The score is computed as

```
TIGERS = Σ coefficient_i × transform_i(feature_i)      (i = 1..9)
```

The Table 2 coefficients are on the **raw feature scale** (`"standardization": "none"` in the spec), which reproduces the locked cutoff of 1.8. If the locked model was instead fitted on standardized features, set `"standardization": "zscore"` and supply the per-feature training `mean`/`std`; those values are not reported in the manuscript and must be confirmed by the corresponding authors.

Eight of the nine features (all `Morph_*`, `Texture_*`, and `Graph_*` features, plus the tumor count/area and tumor-bed angle) are produced by the released `F1`–`F5` code. `Tumor Bed Angle Mean Std` (Feature 3) is computed from the DeepLab v3+ tumor mask by `F2_TumorSegment.compute_architecture_features()`; pass `--feature_dir` to the `tumorseg` command to activate it, and F5 will merge the result automatically. See the `produced_by` / `reproducible_from_released_code` fields in the model spec for details.

**Input:** `slide_features.csv` (or any feature table whose headers match the `column` fields in the model spec)  
**Output:** `tigers_scores.csv` — per-sample TIGERS score and risk group

A minimal, runnable example (input + expected output) is provided under [`examples/`](examples/); see [Verifying the scoring step](#verifying-the-scoring-step).

### Step 6 — Visualization (`F4_Visualization.py`)

Visualizes nuclear segmentation results and cell graphs in ImageScope-compatible format.

**Input:** WSI, feature files, `.xml` ROI annotation  
**Output:** Annotated `.xml` file viewable in ImageScope

## Repository Structure

```
Tigers/
├── main.py                   # CLI dispatcher
├── F1_CellSegment.py         # Nuclear segmentation (HoVer-Net wrapper)
├── F2_TumorSegment.py        # DeepLab v3+ tumor/stroma segmentation
├── F3_FeatureExtract.py      # Feature extraction (calls WSIGraph.py)
├── F5_AggregateFeatures.py   # Per-cell → slide-level feature aggregation
├── F6_TIGERSScore.py         # TIGERS risk score computation
├── F4_Visualization.py       # Visualization (calls utils_xml.py)
├── WSIGraph.py               # Core feature computation (adapted from sc-MTOP)
├── utils_xml.py              # XML/ImageScope annotation utilities
├── preprocessing/            # H&E color normalization + quality control
│   ├── color_normalization.py
│   └── quality_control.py
├── F2_TumorSegment/          # DeepLab v3+ module docs
├── tigers_model/
│   └── locked_coefficients.json  # Locked nine-feature model (names, columns, coefficients)
├── deeplabv3-plus-pytorch-main/  # DeepLab v3+ code (weights downloaded separately)
│   ├── deeplab.py
│   ├── nets/
│   ├── utils/
│   └── SOURCE.md             # upstream provenance + license
├── Hover/                    # HoVer-Net (see Hover/SOURCE.md for provenance)
├── examples/                 # Minimal runnable scoring example (input + expected output)
├── tests/                    # test_scoring.py — verifies scoring end-to-end
├── THIRD_PARTY_NOTICES.md    # Reused-code sources, commits, modifications, licenses
├── VERSION
└── requirements.txt
```

Model training scripts and internal analysis code are not part of this
inference repository; the reused upstream components and their licenses are
documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Requirements

### Python and packages
- **Python 3.11.0** (tested with CPython 3.11.0).
- Install dependencies with:
  ```
  pip install -r requirements.txt
  ```
  Pinned versions are in `requirements.txt` (key packages: `torch==1.12.1+cu102`,
  `numpy==1.24.3`, `pandas==1.5.2`, `scikit_image==0.19.2`, `scikit_learn==1.3.0`,
  `opencv_python==4.8.0`, `openslide_python==1.2.0`, `python_igraph==0.10.2`,
  `Pillow==9.3.0`).

The scoring step (Step 5) and its test only require `numpy` and `pandas`; the
Reinhard color-normalization module additionally uses `scikit-image` and
`Pillow`. The full WSI pipeline (Steps 1–4, 6) requires the remaining packages.

### Operating Systems
Tested on Windows 10/11 and Ubuntu 16.04.7 LTS.

### Hardware
- GPU: ≥ 8 GB VRAM (tested on NVIDIA GeForce RTX 2080 Ti)
- RAM: ≥ 128 GB recommended
- Storage: ≥ 100 GB SSD for HoVer-Net tile cache

### OpenSlide
Installation differs between Linux and Windows. Follow the [official documentation](https://openslide.org/api/python/).

## Installation

```
pip install -r requirements.txt
```

## Usage Demo

```bash
# Step 1: Tumor/stroma segmentation (DeepLab v3+)
# --feature_dir activates Tumor_Bed_Angle_Mean_Std computation from the mask
python main.py tumorseg --wsi_path='./wsi/Example001.ndpi' --output_dir='./masks' \
    --feature_dir='./feature'

# Step 2: Nuclear segmentation (~2 h on 2080Ti + SSD)
python main.py segment --input_dir='./wsi' --output_dir='./output'

# Step 3: Feature extraction (~40 min with 128 GB RAM, 8 processes)
python main.py feature --json_path='./output/json/Example001.json' --wsi_path='./wsi/Example001.ndpi' --output_path='./feature'

# Step 4: Slide-level feature aggregation
python main.py aggregate --feature_dir='./feature' --output_csv='./slide_features.csv'

# Step 5: TIGERS scoring
python main.py score --features_csv='./slide_features.csv' --output_csv='./tigers_scores.csv'

# Step 6: Visualization
python main.py visual --feature_path='./feature/Example001' --wsi_path='./wsi/Example001.ndpi' --xml_path='./xml/Example001.xml'
```

Download demo data:
```bash
mkdir -p {wsi,xml,fun_fig}
wget --no-check-certificate --content-disposition -P ./wsi https://github.com/fuscc-deep-path/sc_MTOP/releases/download/Demo/Example001.ndpi
wget --no-check-certificate --content-disposition -P ./xml https://github.com/fuscc-deep-path/sc_MTOP/releases/download/Demo/Example001.xml
```

## Verifying the scoring step

The scoring step (Step 5) can be run and checked without any WSI, weights, or
GPU, using the minimal example in `examples/`:

```bash
# Compute scores from the demo feature table
python main.py score \
    --features_csv=examples/demo_slide_features.csv \
    --output_csv=examples/demo_tigers_scores.out.csv

# The output should match the committed expected result:
#   examples/demo_tigers_scores.expected.csv
```

`examples/demo_slide_features.csv` contains two synthetic samples with all nine
model input columns. `examples/demo_tigers_scores.expected.csv` holds the
expected TIGERS score and risk group for each. An automated check is provided:

```bash
python tests/test_scoring.py      # exits 0 on success, prints PASS/FAIL
```

The test confirms the released model spec applied to the demo inputs reproduces
the expected scores (one high-risk and one low-risk sample at the locked cutoff
of 1.8).

## Data and Code Availability

**Data:** The original patient data are not publicly available due to privacy regulations, but are available from the corresponding authors upon reasonable request.

**Code:** This repository provides the inference pipeline: tumor/stroma segmentation (Step 1), nuclear segmentation (Step 2), single-cell feature extraction (Step 3), slide-level aggregation (Step 4), TIGERS scoring (Step 5), and visualization (Step 6). The locked model (feature names, input columns, and LASSO coefficients) is included in `tigers_model/locked_coefficients.json`, and the scoring step (Step 5) is fully runnable and verifiable from a feature table (see `examples/`). All nine features of the locked model are reproducible from the released code; `Tumor Bed Angle Mean Std` is computed by `F2_TumorSegment.compute_architecture_features()` when the tumorseg command is run with `--feature_dir`. Model training and feature-selection scripts are available from the corresponding authors upon request.


## Acknowledgements

We gratefully acknowledge **Prof. Jun Xu** and the sc-MTOP team (Nanjing University of Information Science and Technology / FUSCC DeepPath) for developing the sc-MTOP computational framework.

The `Hover/` directory is cloned from the official HoVer-Net implementation:

> Graham S, Vu QD, Raza SEA, et al. Hover-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images. *Med Image Anal*. 2019;58:101563.

Full provenance (upstream URLs, commits, modification status, and licenses) for
all reused components is documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

See [LICENSE](LICENSE) for details.
