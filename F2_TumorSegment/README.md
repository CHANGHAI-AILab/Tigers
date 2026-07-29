# F2_TumorSegment — Tumor/Stroma Segmentation (DeepLab v3+)

This module performs tissue-level semantic segmentation of tumor and stromal
regions from H&E WSIs using two DeepLab v3+ models trained on PDAC slides.

## Model Details

| Item | Value |
|---|---|
| Architecture | DeepLab v3+ (Chen et al., arXiv:1706.05587) |
| Backbone | Xception |
| Input size | 512 × 512 px |
| Downsample factor | 16 |
| Classes | 0 = background, 1 = tumor, 2 = stroma |
| Tumor model | `deeplabv3-plus-pytorch-main/logtumor1129/best_epoch_weights.pth` |
| Stroma model | `deeplabv3-plus-pytorch-main/logstroma1122/best_epoch_weights.pth` |

## Pre-trained Weights

Model weights are not included in this repository due to file size.

Download from the [Releases page](../../releases), or contact the corresponding
authors (bianyun2012@foxmail.com).

Place the weights at:
```
deeplabv3-plus-pytorch-main/
  logtumor1129/best_epoch_weights.pth
  logstroma1122/best_epoch_weights.pth
```

## Usage

Via `main.py` (recommended):
```bash
python main.py tumorseg \
    --wsi_path ./wsi/Example001.ndpi \
    --output_dir ./masks
```

Standalone:
```bash
python F2_TumorSegment.py \
    --wsi_path ./wsi/Example001.ndpi \
    --output_dir ./masks \
    --tumor_model deeplabv3-plus-pytorch-main/logtumor1129/best_epoch_weights.pth \
    --stroma_model deeplabv3-plus-pytorch-main/logstroma1122/best_epoch_weights.pth
```

Optional flags: `--tumor_only` / `--stroma_only`

## Output

For each WSI (`{stem}`), the following files are produced:

```
masks/
  {stem}/
    tiles/          # 512x512 tiles at 40x (intermediate)
    pred_tumor/     # per-tile tumor prediction masks
    pred_stroma/    # per-tile stroma prediction masks
  {stem}_tumor.tiff   # full-slide tumor mask (half native resolution)
  {stem}_tumor.jpg    # tumor mask thumbnail
  {stem}_stroma.tiff  # full-slide stroma mask
  {stem}_stroma.jpg   # stroma mask thumbnail
```

Mask pixel values: `0` = negative, `1` = positive (binary).

## Pipeline

1. **Slice** — WSI tiled into 512×512 patches at 40× using OpenSlide (no external tools required)
2. **Predict** — DeepLab v3+ assigns each pixel to background / tumor / stroma
3. **Reassemble** — patches merged into a full-slide mask at half native resolution

## Reference

Chen LC, Papandreou G, Schroff F, Adam H. Rethinking Atrous Convolution for
Semantic Image Segmentation. arXiv:1706.05587. 2017.
