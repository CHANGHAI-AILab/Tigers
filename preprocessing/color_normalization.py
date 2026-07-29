"""
Reinhard H&E Color Normalization for Histology Images.

Implements the Reinhard et al. (2001) statistical color-transfer method, applied
in the CIELAB color space, as used for all whole-slide images across all cohorts
in this study before feature extraction.

The method matches the per-channel mean and standard deviation of a source image
in Lab space to those of a reference (target) image:

    L*a*b*_out = (L*a*b*_in - mean_src) / std_src * std_tgt + mean_tgt

Reference:
    Reinhard E, Ashikhmin M, Gooch B, Shirley P. Color transfer between images.
    IEEE Computer Graphics and Applications. 2001;21(5):34-41.
"""

import argparse
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from skimage.color import rgb2lab, lab2rgb


# ---------------------------------------------------------------------------
# Reference Lab statistics (mean, std) per channel (L*, a*, b*) derived from
# a representative well-stained H&E reference slide used across all cohorts.
# To use a different reference image, call ReinhardNormalizer().fit(ref_image).
# ---------------------------------------------------------------------------
DEFAULT_TARGET_MEANS = np.array([65.0, 20.0, -12.0], dtype=np.float64)
DEFAULT_TARGET_STDS  = np.array([15.0,  8.0,   6.0], dtype=np.float64)


class ReinhardNormalizer:
    """
    Reinhard H&E stain normalizer (statistical color transfer in Lab space).

    Parameters
    ----------
    luminosity_threshold : float
        Pixels whose OD is below this threshold are treated as background and
        excluded when estimating source statistics (default 0.15). Set to None
        to use every pixel.
    """

    def __init__(self, luminosity_threshold: Optional[float] = 0.15):
        self.luminosity_threshold = luminosity_threshold
        # Pre-load default target statistics so transform() works even without
        # an explicit fit() call.
        self.target_means: np.ndarray = DEFAULT_TARGET_MEANS.copy()
        self.target_stds: np.ndarray = DEFAULT_TARGET_STDS.copy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _tissue_mask(self, image: np.ndarray) -> np.ndarray:
        """Boolean mask of foreground (tissue) pixels via an OD threshold."""
        if self.luminosity_threshold is None:
            return np.ones(image.shape[:2], dtype=bool)
        img = np.clip(image.astype(np.float64), 1, 255)
        od = -np.log(img / 255.0)
        return np.linalg.norm(od, axis=2) > self.luminosity_threshold

    def _lab_stats(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) per Lab channel over tissue pixels."""
        lab = rgb2lab(image.astype(np.float64) / 255.0)
        mask = self._tissue_mask(image)
        pixels = lab[mask] if mask.any() else lab.reshape(-1, 3)
        mean = pixels.mean(axis=0)
        std = pixels.std(axis=0)
        std = np.where(std < 1e-6, 1e-6, std)
        return mean, std

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, target_image: np.ndarray) -> "ReinhardNormalizer":
        """
        Learn the target Lab mean/std from a reference image.

        Parameters
        ----------
        target_image : ndarray  uint8 RGB, shape (H, W, 3)
        """
        self.target_means, self.target_stds = self._lab_stats(target_image)
        return self

    def transform(self, source_image: np.ndarray) -> np.ndarray:
        """
        Normalize *source_image* to match the target Lab statistics.

        Parameters
        ----------
        source_image : ndarray  uint8 RGB, shape (H, W, 3)

        Returns
        -------
        normalized : ndarray  uint8 RGB, shape (H, W, 3)
        """
        h, w = source_image.shape[:2]
        lab = rgb2lab(source_image.astype(np.float64) / 255.0)

        src_mean, src_std = self._lab_stats(source_image)

        # Standardize to zero-mean/unit-std, then rescale to the target moments.
        normed = (lab.reshape(-1, 3) - src_mean) / src_std
        normed = normed * self.target_stds + self.target_means
        normed = normed.reshape(h, w, 3)

        # Clip to the valid Lab gamut before converting back to RGB.
        normed[..., 0] = np.clip(normed[..., 0], 0.0, 100.0)
        normed[..., 1] = np.clip(normed[..., 1], -128.0, 127.0)
        normed[..., 2] = np.clip(normed[..., 2], -128.0, 127.0)

        rgb = lab2rgb(normed)
        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        return rgb

    def fit_transform(
        self, source_image: np.ndarray, target_image: np.ndarray
    ) -> np.ndarray:
        """Fit on *target_image* then normalize *source_image*."""
        self.fit(target_image)
        return self.transform(source_image)


# ---------------------------------------------------------------------------
# Tile-level convenience wrapper
# ---------------------------------------------------------------------------
def normalize_wsi_tile(
    tile_image: np.ndarray,
    normalizer: Optional[ReinhardNormalizer] = None,
) -> np.ndarray:
    """
    Normalize a single WSI tile.

    Parameters
    ----------
    tile_image : ndarray  uint8 RGB, shape (H, W, 3)
    normalizer : ReinhardNormalizer, optional
        If None, a default normalizer (with the built-in reference Lab
        statistics) is created automatically.

    Returns
    -------
    normalized_tile : ndarray  uint8 RGB
    """
    if normalizer is None:
        normalizer = ReinhardNormalizer()
    return normalizer.transform(tile_image)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Reinhard H&E color normalization for histology images."
    )
    parser.add_argument("--input", required=True, help="Path to source tile/image.")
    parser.add_argument("--output", required=True, help="Path to write normalized image.")
    parser.add_argument(
        "--target",
        default=None,
        help="Optional path to a target (reference) image. "
             "If omitted, the built-in default Lab statistics are used.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)

    src = np.array(Image.open(args.input).convert("RGB"))
    normalizer = ReinhardNormalizer()

    if args.target:
        tgt = np.array(Image.open(args.target).convert("RGB"))
        normalizer.fit(tgt)

    result = normalizer.transform(src)
    Image.fromarray(result).save(args.output)
    print(f"Saved normalized image to {args.output}")


if __name__ == "__main__":
    main()
