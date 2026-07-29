# Source: DeepLab v3+ (PyTorch)

- Upstream: https://github.com/bubbliiiing/deeplabv3-plus-pytorch
- Commit: `90dee2706938fa3a76e9bb8f5fcfbaf90517e08a` (HEAD as of 2026-07-29; exact vendored revision not recorded at cloning time)
- Modification: modified — training/inference scripts adapted for PDAC tumor
  and stroma segmentation. Project-specific training data-preparation scripts
  (create_big_mask_batches*, create_mask_3*, cal_each_area, class_num,
  checkimage_ERROR) are not part of this public inference release.
- License: MIT (bubbliiiing/deeplabv3-plus-pytorch). Retain the upstream LICENSE
  file with this directory.
- Method reference: Chen L-C, Papandreou G, Schroff F, Adam H. Rethinking Atrous
  Convolution for Semantic Image Segmentation. arXiv:1706.05587. 2017.

See the repository-level [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
