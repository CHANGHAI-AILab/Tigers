"""
Quality Control (QC) checks for H&E WSI slides — PDAC study.

Three failure categories (per manuscript):
  - Tissue folds         ~38.5 %
  - Suboptimal staining  ~30.8 %
  - Insufficient tumour  ~30.8 %

Usage (CLI):
    python preprocessing/quality_control.py \
        --wsi_dir ./wsi --mask_dir ./masks --output_csv ./qc_results.csv
"""

import argparse
import csv
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu


# ---------------------------------------------------------------------------
# 1. Tissue-fold detection
# ---------------------------------------------------------------------------

def check_tissue_folds(
    thumbnail_image: np.ndarray,
    variance_threshold: float = 500.0,
    fold_area_fraction: float = 0.05,
) -> Tuple[bool, float]:
    """
    Detect tissue folds via local grayscale variance.

    A sliding-window approach marks each window as "folded" when its local
    variance exceeds *variance_threshold*.  If the fraction of such windows
    surpasses *fold_area_fraction* the slide is flagged.

    Parameters
    ----------
    thumbnail_image : ndarray  uint8 RGB or grayscale
    variance_threshold : float  per-pixel variance cut-off (default 500)
    fold_area_fraction : float  maximum allowed fold fraction (default 0.05)

    Returns
    -------
    passed : bool   True  = no significant folds detected
    fold_fraction : float   fraction of high-variance windows
    """
    if thumbnail_image.ndim == 3:
        gray = cv2.cvtColor(thumbnail_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = thumbnail_image.copy()

    gray = gray.astype(np.float32)

    # Compute local variance over an 11x11 sliding window.
    # Var = E[x^2] - (E[x])^2, using box (mean) filters for the expectations.
    kernel_size = 11
    ksize = (kernel_size, kernel_size)
    local_mean = cv2.boxFilter(gray, ddepth=-1, ksize=ksize, normalize=True)
    local_sq_mean = cv2.boxFilter(gray ** 2, ddepth=-1, ksize=ksize, normalize=True)
    local_var = local_sq_mean - local_mean ** 2

    # Exclude near-white (background) pixels from fold analysis.
    # Use Otsu to adaptively separate tissue from bright background, but cap
    # the threshold so extremely dark slides still exclude true white.
    gray_u8 = gray.astype(np.uint8)
    try:
        otsu_t = float(threshold_otsu(gray_u8))
    except (ValueError, RuntimeError):
        otsu_t = 230.0
    bg_threshold = min(max(otsu_t, 200.0), 240.0)
    tissue_mask = gray < bg_threshold  # background is near-white
    tissue_pixels = tissue_mask.sum()

    if tissue_pixels == 0:
        # Entirely background — no tissue to evaluate
        return True, 0.0

    high_var = (local_var > variance_threshold) & tissue_mask
    fold_fraction = high_var.sum() / float(tissue_pixels)

    passed = fold_fraction <= fold_area_fraction
    return passed, float(fold_fraction)


# ---------------------------------------------------------------------------
# 2. Staining quality check
# ---------------------------------------------------------------------------

def check_staining_quality(
    thumbnail_image: np.ndarray,
    min_saturation: float = 0.15,
    he_pixel_fraction: float = 0.30,
) -> Tuple[bool, str]:
    """
    Assess H&E staining quality via HSV colour analysis.

    Hematoxylin: blue-purple, hue ~240-300 deg (0.67-0.83 in [0,1])
    Eosin:       pink,        hue ~300-360 deg (0.83-1.00 in [0,1])

    Parameters
    ----------
    thumbnail_image : ndarray  uint8 RGB
    min_saturation : float  minimum mean saturation (washed-out threshold)
    he_pixel_fraction : float  minimum fraction of stained pixels required

    Returns
    -------
    passed : bool
    reason : str  empty string if passed, failure description otherwise
    """
    hsv = cv2.cvtColor(thumbnail_image, cv2.COLOR_RGB2HSV).astype(np.float32)
    # OpenCV HSV: H in [0,180], S in [0,255], V in [0,255]
    H = hsv[:, :, 0] / 180.0  # normalise to [0, 1]
    S = hsv[:, :, 1] / 255.0
    V = hsv[:, :, 2] / 255.0

    # Tissue pixels: not too bright (not background) and has some saturation
    tissue_mask = (V < 0.92) & (S > 0.05)
    n_tissue = tissue_mask.sum()

    if n_tissue == 0:
        return False, "No tissue detected"

    # Washed-out check: mean saturation over tissue
    mean_sat = S[tissue_mask].mean()
    if mean_sat < min_saturation:
        return False, f"Washed-out staining (mean saturation={mean_sat:.3f})"

    # Over-stained check: very high saturation
    if mean_sat > 0.90:
        return False, f"Possible over-staining (mean saturation={mean_sat:.3f})"

    # Check presence of H (blue-purple: H in [0.60, 0.85]) and
    # E (pink: H in [0.83, 1.00] or H in [0.00, 0.05]) pixels
    stained_mask = tissue_mask & (S > 0.12)

    hematoxylin_mask = stained_mask & (H >= 0.60) & (H <= 0.85)
    eosin_mask = stained_mask & ((H >= 0.83) | (H <= 0.05))

    total_pixels = float(thumbnail_image.shape[0] * thumbnail_image.shape[1])
    he_fraction = (hematoxylin_mask.sum() + eosin_mask.sum()) / total_pixels

    if he_fraction < he_pixel_fraction:
        return False, (
            f"Insufficient H&E staining coverage "
            f"(he_fraction={he_fraction:.3f}, required={he_pixel_fraction:.3f})"
        )

    return True, ""


# ---------------------------------------------------------------------------
# 3. Tumour content check
# ---------------------------------------------------------------------------

def check_tumor_content(
    tumor_mask_path: str,
    min_tumor_fraction: float = 0.05,
) -> Tuple[bool, float]:
    """
    Check whether the slide contains sufficient tumour area.

    Parameters
    ----------
    tumor_mask_path : str  path to binary tumour segmentation mask (PNG/TIF)
    min_tumor_fraction : float  minimum tumour/tissue fraction (default 0.05)

    Returns
    -------
    passed : bool
    tumor_fraction : float   tumour pixels / total non-background pixels
    """
    mask_img = np.array(Image.open(tumor_mask_path).convert("L"))
    # Assume mask: >0 = tumour, 0 = non-tumour
    tumor_pixels = (mask_img > 0).sum()
    total_pixels = mask_img.size
    if total_pixels == 0:
        return False, 0.0
    tumor_fraction = tumor_pixels / float(total_pixels)
    passed = tumor_fraction >= min_tumor_fraction
    return passed, float(tumor_fraction)


# ---------------------------------------------------------------------------
# 4. Master QC runner
# ---------------------------------------------------------------------------

def run_qc(
    wsi_thumbnail_path: str,
    tumor_mask_path: Optional[str] = None,
    variance_threshold: float = 500.0,
    fold_area_fraction: float = 0.05,
    min_saturation: float = 0.15,
    he_pixel_fraction: float = 0.30,
    min_tumor_fraction: float = 0.05,
) -> dict:
    """
    Run all QC checks for a single slide.

    Parameters
    ----------
    wsi_thumbnail_path : str  path to slide thumbnail (RGB image)
    tumor_mask_path : str or None  path to tumour mask; skipped if None

    Returns
    -------
    result : dict with keys
        passed  : bool
        checks  : dict  — individual check outcomes
        reason  : str   — failure reason(s), empty if passed
    """
    thumbnail = np.array(Image.open(wsi_thumbnail_path).convert("RGB"))

    checks: dict = {}
    reasons: list = []

    # --- Tissue folds ---
    fold_pass, fold_frac = check_tissue_folds(
        thumbnail, variance_threshold, fold_area_fraction
    )
    checks["tissue_folds"] = {
        "passed": fold_pass,
        "fold_fraction": round(fold_frac, 4),
    }
    if not fold_pass:
        reasons.append(f"Tissue folds detected (fold_fraction={fold_frac:.4f})")

    # --- Staining quality ---
    stain_pass, stain_reason = check_staining_quality(
        thumbnail, min_saturation, he_pixel_fraction
    )
    checks["staining_quality"] = {
        "passed": stain_pass,
        "reason": stain_reason,
    }
    if not stain_pass:
        reasons.append(f"Suboptimal staining: {stain_reason}")

    # --- Tumour content ---
    if tumor_mask_path and os.path.isfile(tumor_mask_path):
        tumor_pass, tumor_frac = check_tumor_content(
            tumor_mask_path, min_tumor_fraction
        )
        checks["tumor_content"] = {
            "passed": tumor_pass,
            "tumor_fraction": round(tumor_frac, 4),
        }
        if not tumor_pass:
            reasons.append(
                f"Insufficient tumour content (fraction={tumor_frac:.4f})"
            )
    else:
        checks["tumor_content"] = {"passed": None, "tumor_fraction": None}

    overall_passed = all(
        v["passed"] for v in checks.values() if v["passed"] is not None
    )
    return {
        "passed": overall_passed,
        "checks": checks,
        "reason": "; ".join(reasons),
    }


# ---------------------------------------------------------------------------
# 5. Batch QC
# ---------------------------------------------------------------------------

def fun_qc(
    wsi_dir: str,
    mask_dir: Optional[str],
    output_csv: str,
    thumbnail_suffix: str = ".png",
    mask_suffix: str = ".png",
) -> None:
    """
    Run QC over a directory of slide thumbnails and write results to CSV.

    Parameters
    ----------
    wsi_dir : str      directory containing slide thumbnail images
    mask_dir : str     directory containing tumour masks (may be None)
    output_csv : str   output CSV file path
    thumbnail_suffix : str  file extension filter for thumbnails
    mask_suffix : str       file extension filter for masks
    """
    wsi_path = Path(wsi_dir)
    thumbnails = sorted(wsi_path.glob(f"*{thumbnail_suffix}"))

    if not thumbnails:
        print(f"[WARN] No {thumbnail_suffix} files found in {wsi_dir}")
        return

    fieldnames = [
        "slide_id",
        "passed",
        "reason",
        "fold_fraction",
        "fold_passed",
        "staining_passed",
        "staining_reason",
        "tumor_fraction",
        "tumor_passed",
    ]

    rows = []
    for thumb_path in thumbnails:
        slide_id = thumb_path.stem
        mask_path = None
        if mask_dir:
            candidate = Path(mask_dir) / f"{slide_id}{mask_suffix}"
            if candidate.is_file():
                mask_path = str(candidate)

        try:
            result = run_qc(str(thumb_path), tumor_mask_path=mask_path)
        except Exception as exc:
            print(f"[ERROR] {slide_id}: {exc}")
            result = {
                "passed": False,
                "checks": {},
                "reason": f"Exception: {exc}",
            }

        checks = result.get("checks", {})
        folds = checks.get("tissue_folds", {})
        stain = checks.get("staining_quality", {})
        tumor = checks.get("tumor_content", {})

        rows.append({
            "slide_id": slide_id,
            "passed": result["passed"],
            "reason": result["reason"],
            "fold_fraction": folds.get("fold_fraction", ""),
            "fold_passed": folds.get("passed", ""),
            "staining_passed": stain.get("passed", ""),
            "staining_reason": stain.get("reason", ""),
            "tumor_fraction": tumor.get("tumor_fraction", ""),
            "tumor_passed": tumor.get("passed", ""),
        })
        status = "PASS" if result["passed"] else "FAIL"
        print(f"  {slide_id}: {status}  {result['reason']}")

    with open(output_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_pass = sum(1 for r in rows if r["passed"])
    print(f"\nQC complete: {n_pass}/{len(rows)} slides passed. Results -> {output_csv}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Quality control for H&E WSI slides (PDAC study)."
    )
    parser.add_argument("--wsi_dir", required=True, help="Directory of slide thumbnails.")
    parser.add_argument("--mask_dir", default=None, help="Directory of tumour masks.")
    parser.add_argument("--output_csv", required=True, help="Output CSV path.")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    fun_qc(args.wsi_dir, args.mask_dir, args.output_csv)


if __name__ == "__main__":
    main()

