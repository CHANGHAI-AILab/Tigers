# coding=utf-8
"""
F2_TumorSegment.py — Tumor/Stroma Segmentation for PDAC H&E WSIs

Uses two DeepLab v3+ models (Xception backbone, num_classes=3) trained on
PDAC slides to produce tissue-level tumor and stroma masks.

Pipeline:
  1. Slice WSI into 512x512 tiles at 40x using OpenSlide
  2. Run DeepLab v3+ inference on each tile
  3. Reassemble tiles into a full-slide binary mask
  4. Save mask as .tiff (half-resolution) and .jpg thumbnail

Pre-trained models (not included — download from Releases or contact authors):
  deeplabv3-plus-pytorch-main/logtumor1129/best_epoch_weights.pth
  deeplabv3-plus-pytorch-main/logstroma1122/best_epoch_weights.pth

Usage (called from main.py):
  python main.py tumorseg --wsi_path ./wsi/Example001.ndpi --output_dir ./masks \
      --feature_dir ./feature

Standalone usage:
  python F2_TumorSegment.py \
      --wsi_path ./wsi/Example001.ndpi \
      --output_dir ./masks \
      --tumor_model ./deeplabv3-plus-pytorch-main/logtumor1129/best_epoch_weights.pth \
      --stroma_model ./deeplabv3-plus-pytorch-main/logstroma1122/best_epoch_weights.pth
"""

import os
import sys
import argparse
import numpy as np
import warnings
from pathlib import Path
from tqdm import tqdm

import cv2
from PIL import Image

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Add the DeepLab directory to sys.path so we can import its modules
# ---------------------------------------------------------------------------
DEEPLAB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "deeplabv3-plus-pytorch-main")
if DEEPLAB_DIR not in sys.path:
    sys.path.insert(0, DEEPLAB_DIR)

try:
    from deeplab import DeeplabV3
except ImportError:
    raise ImportError(
        "Cannot import DeeplabV3. Make sure the deeplabv3-plus-pytorch-main/ "
        "directory exists inside the project root.\n"
        f"Expected path: {DEEPLAB_DIR}"
    )

try:
    import openslide
except ImportError:
    raise ImportError(
        "openslide-python is required. Install it following "
        "https://openslide.org/api/python/"
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TILE_SIZE   = 512    # DeepLab input/output size (pixels at target magnification)
TARGET_MAG  = 40     # Target magnification for feature extraction
# Class indices output by the DeepLab model
CLASS_BG     = 0
CLASS_TUMOR  = 1
CLASS_STROMA = 2


# ---------------------------------------------------------------------------
# Step 1: Tile WSI with OpenSlide
# ---------------------------------------------------------------------------
def slice_wsi(wsi_path: str, tile_dir: str, tile_size: int = TILE_SIZE,
              target_mag: int = TARGET_MAG) -> dict:
    """
    Slice a WSI into non-overlapping tiles at the target magnification.

    Returns metadata dict with keys: wsi_w, wsi_h, mag, downsample, n_tiles.
    Tiles are saved as .tif under tile_dir with filename pattern:
        {stem}_x{x}_y{y}_s{tile_size}.tif
    """
    os.makedirs(tile_dir, exist_ok=True)

    slide    = openslide.OpenSlide(wsi_path)
    # Native magnification
    mag_str  = slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, None)
    if mag_str is None:
        print("[WARNING] Could not read magnification from WSI; assuming 40x.")
        native_mag = 40
    else:
        native_mag = float(mag_str)

    # Downsample factor to reach target_mag from native_mag
    ds        = native_mag / target_mag
    level     = slide.get_best_level_for_downsample(ds)
    level_ds  = slide.level_downsamples[level]
    wsi_w, wsi_h = slide.level_dimensions[0]   # native resolution

    # Tile size at native resolution
    native_tile = int(tile_size * ds)

    stem      = Path(wsi_path).stem
    n_x       = int(np.ceil(wsi_w / native_tile))
    n_y       = int(np.ceil(wsi_h / native_tile))

    existing  = set(os.listdir(tile_dir))
    n_tiles   = 0
    for xi in range(n_x):
        for yi in range(n_y):
            x = min(xi * native_tile, wsi_w - native_tile)
            y = min(yi * native_tile, wsi_h - native_tile)
            fname = f"{stem}_x{x}_y{y}_s{native_tile}.tif"
            if fname in existing:
                n_tiles += 1
                continue
            region = slide.read_region((x, y), level,
                                       (tile_size, tile_size)).convert("RGB")
            region.save(os.path.join(tile_dir, fname))
            n_tiles += 1

    slide.close()
    return {
        "wsi_w":     wsi_w,
        "wsi_h":     wsi_h,
        "native_mag": native_mag,
        "ds":         ds,
        "native_tile": native_tile,
        "n_tiles":    n_tiles,
        "stem":       stem,
    }


# ---------------------------------------------------------------------------
# Step 2: Run DeepLab v3+ inference on tiles
# ---------------------------------------------------------------------------
def predict_tiles(tile_dir: str, pred_dir: str, model_path: str) -> None:
    """
    Run DeepLab v3+ on every tile in tile_dir and save segmentation masks
    (class-index PNG) to pred_dir.

    mask pixel values:
        0 = background
        1 = tumor  (class 1 per trained model)
        2 = stroma (class 2 per trained model)
    """
    os.makedirs(pred_dir, exist_ok=True)

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model weights not found: {model_path}\n"
            "Download from the GitHub Releases page or contact the corresponding authors."
        )

    print(f"Loading DeepLab model from {model_path} ...")
    deeplab = DeeplabV3(model_path)

    tile_files = [f for f in os.listdir(tile_dir)
                  if f.lower().endswith((".tif", ".tiff", ".png", ".jpg"))]

    print(f"Predicting {len(tile_files)} tiles ...")
    for fname in tqdm(tile_files):
        out_path = os.path.join(pred_dir, fname.rsplit(".", 1)[0] + ".png")
        if os.path.isfile(out_path):
            continue
        img   = Image.open(os.path.join(tile_dir, fname))
        # get_miou_png returns a PIL Image with raw class indices (uint8)
        pmask = deeplab.get_miou_png(img)
        pmask.save(out_path)


# ---------------------------------------------------------------------------
# Step 3: Reassemble tiles into full-slide mask
# ---------------------------------------------------------------------------
def reassemble_mask(tile_dir: str, pred_dir: str, output_path: str,
                    meta: dict, target_class: int) -> None:
    """
    Reassemble predicted tile masks into a single full-slide binary mask.

    The mask is stored at half native resolution to keep file sizes manageable.
    Saves:
        {output_path}.tiff  — binary mask at (wsi_h/2, wsi_w/2), uint8 {0,1}
        {output_path}.jpg   — thumbnail at 1/10 scale
    """
    from skimage.transform import resize as sk_resize
    from skimage import io as sk_io
    try:
        import tifffile
    except ImportError:
        raise ImportError("tifffile is required: pip install tifffile")

    wsi_w  = meta["wsi_w"]
    wsi_h  = meta["wsi_h"]
    nt     = meta["native_tile"]     # native-res tile size

    # Canvas at half native resolution
    mask_h = int(np.ceil(wsi_h / 2))
    mask_w = int(np.ceil(wsi_w / 2))
    canvas = np.zeros((mask_h, mask_w), dtype=np.uint8)

    pred_files = [f for f in os.listdir(pred_dir) if f.lower().endswith(".png")]

    for fname in tqdm(pred_files, desc="Reassembling"):
        # Parse x, y from filename pattern: {stem}_x{x}_y{y}_s{size}.png
        try:
            base = fname.rsplit(".", 1)[0]
            parts = base.split("_")
            x = int([p for p in parts if p.startswith("x")][-1][1:])
            y = int([p for p in parts if p.startswith("y")][-1][1:])
        except (IndexError, ValueError):
            print(f"[WARNING] Could not parse coordinates from {fname}; skipping.")
            continue

        pmask = np.array(Image.open(os.path.join(pred_dir, fname)))
        # Binary: 1 where pixel belongs to target_class
        binary = (pmask == target_class).astype(np.uint8)
        # Coordinates in half-resolution canvas
        cx = int(x / 2)
        cy = int(y / 2)
        tile_h, tile_w = binary.shape
        canvas[cy: cy + tile_h, cx: cx + tile_w] = binary

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tifffile.imwrite(output_path + ".tiff", canvas)

    # Thumbnail
    thumb = sk_resize(canvas, (canvas.shape[0] // 10, canvas.shape[1] // 10),
                      preserve_range=True).astype(np.uint8) * 255
    sk_io.imsave(output_path + ".jpg", thumb)
    print(f"Saved mask: {output_path}.tiff")
    print(f"Saved thumbnail: {output_path}.jpg")


# ---------------------------------------------------------------------------
# Architecture feature extraction from tumor mask (Table 2, Features 1-3)
# ---------------------------------------------------------------------------
def compute_architecture_features(
    tumor_mask_path: str,
    sample_name: str,
    output_dir: str,
    connectivity_gap_px: int = 100,
) -> dict:
    """
    Compute the Tumor_Bed_Angle_Mean_Std architecture feature from the F2 mask.

    Tumor_Bed_Angle_Mean_Std (Table 2, Feature 3; coefficient −0.00007):
        Standard deviation of the principal-axis orientations of tumor beds.

    Tumor bed definition (manuscript):
        "A group of interconnected neoplastic glands separated by no more than
        100 pixels." Two gland regions are considered part of the same bed if
        they are no more than connectivity_gap_px pixels apart.

    Implementation:
        1. Dilate the binary tumor mask by connectivity_gap_px // 2 pixels
           (disk footprint), so that adjacent glands within the gap threshold
           merge into a single connected region.
        2. Label connected components of the dilated mask → each component is
           one tumor bed.
        3. Compute the principal-axis orientation (angle of major inertia axis,
           radians from horizontal → converted to degrees) for each bed.
        4. Tumor_Bed_Angle_Mean_Std = population std of those orientations.

    Note: All_Tumor_Count and Mean_Tumor_Area are sourced from HoVer-Net (F1)
    and aggregated in F5; this function computes only the mask-derived feature.

    Parameters
    ----------
    tumor_mask_path : str
        Path to the {stem}_tumor.tiff produced by segment_wsi().
    sample_name : str
        Sample identifier written to the output CSV 'sample' column.
    output_dir : str
        Directory where {sample_name}_ArchFeats.csv is written. This should be
        the same per-sample folder used by F3/F5, i.e. {feature_dir}/{sample}.
    connectivity_gap_px : int
        Maximum pixel gap between glands to be merged into the same tumor bed.
        Default 100, matching the manuscript definition.

    Returns
    -------
    dict  {sample: str, Tumor_Bed_Angle_Mean_Std: float}

    The CSV is read by F5_AggregateFeatures when it finds
    {feature_dir}/{sample}/{sample}_ArchFeats.csv alongside the F3 outputs.
    """
    import pandas as pd
    from skimage.measure import label, regionprops
    from skimage.morphology import binary_dilation, disk

    # ---- Load mask ----
    try:
        import tifffile
        mask = tifffile.imread(tumor_mask_path)
    except Exception:
        mask = np.array(Image.open(tumor_mask_path))

    if mask.ndim > 2:
        mask = mask[:, :, 0]
    binary = (mask > 0)

    # ---- Merge glands within connectivity_gap_px into tumor beds ----
    # Dilating by half the gap on each side makes two glands at most gap_px
    # apart touch, so they become one connected component.
    dilation_radius = connectivity_gap_px // 2
    dilated = binary_dilation(binary, footprint=disk(dilation_radius))

    # ---- Label tumor beds and compute orientations ----
    labeled = label(dilated, connectivity=2)
    props   = regionprops(labeled)

    if len(props) < 2:
        # Fewer than 2 beds: std is 0 by convention.
        angle_std = 0.0
    else:
        # orientation: angle in [-π/2, π/2] radians from horizontal to major
        # axis of the equivalent inertia ellipse; convert to degrees.
        orientations_deg = np.degrees([p.orientation for p in props])
        angle_std = float(np.std(orientations_deg, ddof=0))

    feats = {"sample": sample_name, "Tumor_Bed_Angle_Mean_Std": angle_std}

    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"{sample_name}_ArchFeats.csv")
    pd.DataFrame([feats]).to_csv(out_csv, index=False)
    print(f"[Architecture features] Saved: {out_csv}  "
          f"(Tumor_Bed_Angle_Mean_Std = {angle_std:.4f} deg, "
          f"{len(props)} beds, gap={connectivity_gap_px}px)")
    return feats


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def segment_wsi(wsi_path: str, output_dir: str,
                tumor_model_path: str, stroma_model_path: str,
                run_tumor: bool = True, run_stroma: bool = True,
                feature_dir: str = None) -> None:
    """
    Full pipeline: tile → predict → reassemble for one WSI.

    Intermediate tiles and predictions are stored under output_dir/{stem}/.
    Final masks are saved as:
        output_dir/{stem}_tumor.tiff / .jpg
        output_dir/{stem}_stroma.tiff / .jpg

    If feature_dir is supplied, architecture features are also computed from
    the tumor mask and saved to {feature_dir}/{stem}/{stem}_ArchFeats.csv,
    ready for F5_AggregateFeatures to pick up.  feature_dir should be the
    same root directory passed to the aggregate command (--feature_dir).
    """
    stem      = Path(wsi_path).stem
    tile_dir  = os.path.join(output_dir, stem, "tiles")
    os.makedirs(tile_dir, exist_ok=True)

    print(f"\n[F2_TumorSegment] Processing: {stem}")
    print("Step 1 — Slicing WSI into tiles ...")
    meta = slice_wsi(wsi_path, tile_dir)
    print(f"  → {meta['n_tiles']} tiles, native_mag={meta['native_mag']}x, "
          f"WSI size={meta['wsi_w']}x{meta['wsi_h']}")

    if run_tumor:
        print("\nStep 2a — Tumor segmentation ...")
        pred_dir_tumor = os.path.join(output_dir, stem, "pred_tumor")
        predict_tiles(tile_dir, pred_dir_tumor, tumor_model_path)
        print("\nStep 3a — Reassembling tumor mask ...")
        out_tumor = os.path.join(output_dir, f"{stem}_tumor")
        reassemble_mask(tile_dir, pred_dir_tumor, out_tumor, meta,
                        target_class=CLASS_TUMOR)

        # Step 4 — Architecture features (Tumor_Bed_Angle_Mean_Std)
        if feature_dir is not None:
            print("\nStep 4 — Computing architecture features from tumor mask ...")
            arch_sample_dir = os.path.join(feature_dir, stem)
            compute_architecture_features(
                tumor_mask_path=out_tumor + ".tiff",
                sample_name=stem,
                output_dir=arch_sample_dir,
                connectivity_gap_px=100,  # manuscript: glands ≤100 px apart → same bed
            )

    if run_stroma:
        print("\nStep 2b — Stroma segmentation ...")
        pred_dir_stroma = os.path.join(output_dir, stem, "pred_stroma")
        predict_tiles(tile_dir, pred_dir_stroma, stroma_model_path)
        print("\nStep 3b — Reassembling stroma mask ...")
        out_stroma = os.path.join(output_dir, f"{stem}_stroma")
        reassemble_mask(tile_dir, pred_dir_stroma, out_stroma, meta,
                        target_class=CLASS_STROMA)

    print(f"\n[F2_TumorSegment] Done: {stem}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tumor/stroma segmentation of PDAC H&E WSIs (DeepLab v3+)"
    )
    parser.add_argument("--wsi_path",      required=True,
                        help="Path to input WSI (.ndpi / .svs / .mrxs / etc.)")
    parser.add_argument("--output_dir",    required=True,
                        help="Directory for masks and intermediate files")
    parser.add_argument("--tumor_model",
                        default="deeplabv3-plus-pytorch-main/logtumor1129/best_epoch_weights.pth",
                        help="Path to tumor model weights")
    parser.add_argument("--stroma_model",
                        default="deeplabv3-plus-pytorch-main/logstroma1122/best_epoch_weights.pth",
                        help="Path to stroma model weights")
    parser.add_argument("--tumor_only",  action="store_true",
                        help="Run tumor segmentation only")
    parser.add_argument("--stroma_only", action="store_true",
                        help="Run stroma segmentation only")
    args = parser.parse_args()

    run_tumor  = not args.stroma_only
    run_stroma = not args.tumor_only

    segment_wsi(
        wsi_path=args.wsi_path,
        output_dir=args.output_dir,
        tumor_model_path=args.tumor_model,
        stroma_model_path=args.stroma_model,
        run_tumor=run_tumor,
        run_stroma=run_stroma,
    )
