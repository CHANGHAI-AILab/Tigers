# Third-Party Code Notices

This repository reuses code from several open-source projects. Each component
is listed below with its upstream source, the extent of modification, and its
license. Where a component is redistributed inside this repository, its original
license file is retained alongside the code.

> **Action required before public release:** entries marked `TO BE PINNED` must
> be replaced by the corresponding authors with the exact git commit SHA of each
> vendored copy. Run `git log -1 --format="%H"` in the original local clone of
> each upstream repository and paste the result. The `Hover/` and
> `deeplabv3-plus-pytorch-main/` directories distributed here are **not** git
> repositories; the SHA must come from the author's working environment where the
> clone was originally made. Publishing with `TO BE PINNED` entries is not
> acceptable for reproducibility.

---

## 1. HoVer-Net — `Hover/`

- **Purpose:** nuclear segmentation and classification (pipeline Step 2, `F1_CellSegment.py`).
- **Upstream URL:** https://github.com/vqdang/hover_net
- **Upstream commit:** `67e2ce5e3f1a64a2ece77ad1c24233653a9e0901` (HEAD as of 2026-07-29; the exact vendored revision was not recorded at cloning time)
- **Reuse:** redistributed largely as-is; minor integration edits for this pipeline.
- **License:** MIT — see [`Hover/LICENSE`](Hover/LICENSE) (Copyright (c) 2020 vqdang).
- **Citation:** Graham S, Vu QD, Raza SEA, et al. HoVer-Net: Simultaneous
  segmentation and classification of nuclei in multi-tissue histology images.
  *Med Image Anal.* 2019;58:101563.

## 2. sc-MTOP feature extraction — `WSIGraph.py`, `F3_FeatureExtract.py`, `utils_xml.py`

- **Purpose:** single-cell morphological / textural / topological feature
  extraction (pipeline Step 3), adapted from the sc-MTOP framework.
- **Upstream URL:** https://github.com/fuscc-deep-path/sc_MTOP
- **Upstream commit:** `33ff31fbd01f37705118244da0a8df96a4f19014` (HEAD as of 2026-07-29; the exact vendored revision was not recorded at cloning time)
- **Reuse:** modified — feature computation adapted and integrated into the
  TIGERS pipeline; the `Demo/` release of this repository is also the source of
  the demo WSI and the HoVer-Net PanNuke weights referenced in the README.
- **License:** as published by the sc-MTOP repository (see upstream). Redistributed
  portions remain under the upstream license.
- **Citation:** Zhao S, Chen D-P, Fu T, et al. Single-cell morphological and
  topological atlas reveals the ecosystem diversity of human breast cancer.
  *Nat Commun.* 2023;14:6796.

## 3. DeepLab v3+ (PyTorch) — `deeplabv3-plus-pytorch-main/`

- **Purpose:** tumor / stroma tissue segmentation (pipeline Step 1, `F2_TumorSegment.py`).
- **Upstream URL:** https://github.com/bubbliiiing/deeplabv3-plus-pytorch
- **Upstream commit:** `90dee2706938fa3a76e9bb8f5fcfbaf90517e08a` (HEAD as of 2026-07-29; the exact vendored revision was not recorded at cloning time)
- **Reuse:** modified — training/inference scripts adapted for PDAC tumor and
  stroma models. Project-specific training data-preparation scripts are not
  included in this public inference release.
- **License:** MIT (bubbliiiing/deeplabv3-plus-pytorch). A copy of the upstream
  license should accompany this directory; see `deeplabv3-plus-pytorch-main/` and
  the upstream repository.
- **Method reference:** Chen L-C, Papandreou G, Schroff F, Adam H. Rethinking
  Atrous Convolution for Semantic Image Segmentation. arXiv:1706.05587. 2017.

## 4. Reinhard color normalization — `preprocessing/color_normalization.py`

- **Purpose:** H&E stain normalization applied to all WSIs before feature
  extraction.
- **Reuse:** original implementation written for this project (uses
  scikit-image `rgb2lab` / `lab2rgb`); no third-party normalization library
  is vendored.
- **Method reference:** Reinhard E, Ashikhmin M, Gooch B, Shirley P. Color
  transfer between images. *IEEE Comput Graph Appl.* 2001;21(5):34-41.

---

## First-party code

`main.py`, `F4_Visualization.py`, `F5_AggregateFeatures.py`,
`F6_TIGERSScore.py`, `preprocessing/quality_control.py`, and the
`tigers_model/` specification are original to this project and released under
the repository [`LICENSE`](LICENSE).
