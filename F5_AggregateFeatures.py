# coding=utf-8
"""
F5_AggregateFeatures.py — Slide-level feature aggregation

The per-cell feature tables produced by F3_FeatureExtract (one row per nucleus)
are aggregated into a single slide-level feature vector. For every numeric
per-cell feature (Morph_*, Texture_*, Graph_*) and every cell type (T = tumor,
I = inflammatory, S = stroma) a fixed set of distribution statistics is
computed, plus per-type cell counts and cell fractions.

This is the step that turns the ~n_cells x n_features cell tables into the
fixed-length slide-level descriptor consumed by the LASSO-Cox model in
F6_TIGERSScore.

Input  (per sample, produced by F3):
    {feature_dir}/{sample}/{sample}_Feats_T.csv
    {feature_dir}/{sample}/{sample}_Feats_I.csv
    {feature_dir}/{sample}/{sample}_Feats_S.csv

Optional input (per sample, produced by F2_TumorSegment when --feature_dir is set):
    {feature_dir}/{sample}/{sample}_ArchFeats.csv
    (contains Tumor_Bed_Angle_Mean_Std; merged automatically when present)

Output:
    {output_csv}  — one row per sample, columns like
                    T_Morph_Area_mean, S_Texture_Entropy_p90, ...
                    plus n_cells_T, frac_T, ...
                    plus Tumor_Bed_Angle_Mean_Std (when ArchFeats present)
                    plus locked-model alias columns (All_Tumor_Count, etc.)

Usage (via main.py):
    python main.py aggregate --feature_dir ./features --output_csv ./slide_features.csv

Standalone:
    python F5_AggregateFeatures.py --feature_dir ./features \
                                   --output_csv ./slide_features.csv
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd

# Cell-type files written by F3_FeatureExtract
CELL_TYPES = ["T", "I", "S"]

# Non-feature / identifier columns that must never be aggregated as features
NON_FEATURE_COLS = {
    "name", "Bbox", "Centroid", "Contour", "CellType",
}

# Only these prefixes are treated as aggregatable per-cell features
FEATURE_PREFIXES = ("Morph_", "Texture_", "Graph_")


# ---------------------------------------------------------------------------
# Column aliases: F5 internal names → locked model column names
# (locked_coefficients.json 'column' field).
#
# F5 emits {CellType}_{F3_column}_{stat} (e.g. T_Morph_CurvMean_mean).
# The locked model uses Table 2 labels that embed cell-type as a suffix or
# omit the redundant prefix for graph features that already encode the pair.
# These aliases are added as *additional* columns in fun5() so F6_TIGERSScore
# finds the exact column names it looks up without any manual renaming.
# ---------------------------------------------------------------------------
_MODEL_COLUMN_ALIASES = {
    # Feature 1 — All_Tumor_Count == F5 cell count for tumor cells
    "n_cells_T":                             "All_Tumor_Count",
    # Feature 2 — Mean_Tumor_Area == mean of Morph_Area over tumor cells
    "T_Morph_Area_mean":                     "Mean_Tumor_Area",
    # Feature 4 — Morph_Curvature_mean_T == mean of Morph_CurvMean (F3)
    #             over tumor cells; "Curvature_mean" is the Table 2 label
    "T_Morph_CurvMean_mean":                 "Morph_Curvature_mean_T",
    # Feature 5 — Morph_Perimeter_min_T == min of Morph_Perimeter (F3)
    #             over tumor cells (requires the 'min' stat below)
    "T_Morph_Perimeter_min":                 "Morph_Perimeter_min_T",
    # Feature 6 — Texture_Entropy_max_T == max of Texture_Entropy (F3)
    #             over tumor cells (requires the 'max' stat below)
    "T_Texture_Entropy_max":                 "Texture_Entropy_max_T",
    # Feature 7 — T-T edge type already identifies the cell pair, so the
    #             F5 cell-type prefix is dropped in the model spec
    "T_Graph_T-T_minEdgeLength_mean":        "Graph_T-T_minEdgeLength_mean",
    # Features 8-9 — same reasoning for S-S graph features
    "S_Graph_S-S_Eccentricity_normed_max":   "Graph_S-S_Eccentricity_normed_max",
    "S_Graph_S-S_Eccentricity_normed_mean":  "Graph_S-S_Eccentricity_normed_mean",
    # Feature 3 — Tumor_Bed_Angle_Mean_Std is emitted directly by F2 into
    #             {sample}_ArchFeats.csv and merged by aggregate_sample();
    #             no renaming needed here.
}


# ---------------------------------------------------------------------------
# Distribution statistics computed for every per-cell feature
# ---------------------------------------------------------------------------
def _skew(x: np.ndarray) -> float:
    """Sample skewness (Fisher-Pearson). Returns 0.0 for degenerate input."""
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return 0.0
    m = x.mean()
    s = x.std()
    if s == 0:
        return 0.0
    return float(np.mean(((x - m) / s) ** 3))


def _kurtosis(x: np.ndarray) -> float:
    """Excess kurtosis. Returns 0.0 for degenerate input."""
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return 0.0
    m = x.mean()
    s = x.std()
    if s == 0:
        return 0.0
    return float(np.mean(((x - m) / s) ** 4) - 3.0)


def _feature_stats(values: np.ndarray) -> dict:
    """
    Compute the fixed set of distribution statistics for one per-cell feature.

    Statistics: mean, std, median, iqr, skew, kurtosis, p10, p90, min, max.
    NaN / inf are dropped before computing; an empty vector yields all-NaN.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {s: np.nan for s in
                ("mean", "std", "median", "iqr", "skew", "kurt",
                 "p10", "p90", "min", "max")}
    p10, p25, p75, p90 = np.percentile(v, [10, 25, 75, 90])
    return {
        "mean":   float(v.mean()),
        "std":    float(v.std()),
        "median": float(np.median(v)),
        "iqr":    float(p75 - p25),
        "skew":   _skew(v),
        "kurt":   _kurtosis(v),
        "p10":    float(p10),
        "p90":    float(p90),
        "min":    float(v.min()),
        "max":    float(v.max()),
    }


# ---------------------------------------------------------------------------
# Per-sample aggregation
# ---------------------------------------------------------------------------
def _numeric_feature_cols(df: pd.DataFrame) -> list:
    """Return the aggregatable feature columns of a per-cell dataframe."""
    cols = []
    for c in df.columns:
        if c in NON_FEATURE_COLS:
            continue
        if not c.startswith(FEATURE_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def aggregate_sample(feature_dir: str, sample_name: str = None) -> dict:
    """
    Aggregate the per-cell CSVs of one sample into a slide-level feature dict.

    Parameters
    ----------
    feature_dir : path to the folder containing this sample's per-cell CSVs.
                  This is the folder F3 writes to, i.e. {output_path}/{sample}/.
    sample_name : sample id; inferred from the folder name if not given.

    Returns
    -------
    dict mapping slide-level feature name -> value, including a 'sample' key.
    """
    if sample_name is None:
        sample_name = os.path.basename(os.path.normpath(feature_dir))

    row = {"sample": sample_name}
    counts = {}

    for cell in CELL_TYPES:
        csv_path = os.path.join(feature_dir, f"{sample_name}_Feats_{cell}.csv")
        if not os.path.isfile(csv_path):
            counts[cell] = 0
            continue
        df = pd.read_csv(csv_path)
        counts[cell] = len(df)
        for col in _numeric_feature_cols(df):
            stats = _feature_stats(df[col].to_numpy())
            for stat_name, stat_val in stats.items():
                row[f"{cell}_{col}_{stat_name}"] = stat_val

    # Cell counts and fractions
    total = sum(counts.values())
    for cell in CELL_TYPES:
        row[f"n_cells_{cell}"] = counts.get(cell, 0)
        row[f"frac_{cell}"] = (counts.get(cell, 0) / total) if total > 0 else 0.0
    row["n_cells_total"] = total

    # Architecture features from F2_TumorSegment (Tumor_Bed_Angle_Mean_Std,
    # etc.) are written to {feature_dir}/{sample}_ArchFeats.csv by
    # compute_architecture_features().  Merge them when present.
    arch_csv = os.path.join(feature_dir, f"{sample_name}_ArchFeats.csv")
    if os.path.isfile(arch_csv):
        arch_df = pd.read_csv(arch_csv)
        arch_row = arch_df.iloc[0].to_dict()
        arch_row.pop("sample", None)
        row.update(arch_row)

    return row


# ---------------------------------------------------------------------------
# Batch entry point
# ---------------------------------------------------------------------------
def fun5(feature_dir: str, output_csv: str, sample_name: str = None) -> pd.DataFrame:
    """
    Aggregate one or many samples into a slide-level feature table.

    If sample_name is given, only that sample's subfolder is aggregated.
    Otherwise every immediate subfolder of feature_dir that contains a
    *_Feats_*.csv file is treated as one sample.

    The union of feature columns across samples is used; samples missing a
    given feature (e.g. no stromal cells) get NaN there.
    """
    sample_dirs = []
    if sample_name is not None:
        sample_dirs.append((sample_name, os.path.join(feature_dir, sample_name)))
    else:
        for entry in sorted(os.listdir(feature_dir)):
            sub = os.path.join(feature_dir, entry)
            if not os.path.isdir(sub):
                continue
            if glob.glob(os.path.join(sub, "*_Feats_*.csv")):
                sample_dirs.append((entry, sub))

    if not sample_dirs:
        raise FileNotFoundError(
            f"No per-cell feature folders found under {feature_dir}. "
            "Expected subfolders each containing {sample}_Feats_{T,I,S}.csv "
            "as produced by F3_FeatureExtract."
        )

    rows = []
    for name, sub in sample_dirs:
        print(f"Aggregating {name} ...")
        rows.append(aggregate_sample(sub, sample_name=name))

    df = pd.DataFrame(rows)
    # Keep 'sample' first, feature columns after
    cols = ["sample"] + [c for c in df.columns if c != "sample"]
    df = df[cols]

    # Add locked-model alias columns so F6_TIGERSScore finds the exact
    # column names in locked_coefficients.json without any manual renaming.
    for src, alias in _MODEL_COLUMN_ALIASES.items():
        if src in df.columns and alias not in df.columns:
            df[alias] = df[src]

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved slide-level features: {output_csv} "
          f"({df.shape[0]} samples x {df.shape[1] - 1} features)")
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate per-cell features into slide-level features"
    )
    parser.add_argument("--feature_dir", required=True,
                        help="Directory containing per-sample F3 output folders")
    parser.add_argument("--output_csv", required=True,
                        help="Path to write the slide-level feature table")
    parser.add_argument("--sample_name", default=None,
                        help="Aggregate only this sample (optional)")
    args = parser.parse_args()

    fun5(args.feature_dir, args.output_csv, sample_name=args.sample_name)
