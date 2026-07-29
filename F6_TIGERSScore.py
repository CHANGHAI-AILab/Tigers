# coding=utf-8
"""
F6_TIGERSScore.py — TIGERS risk score computation

Applies the locked nine-feature LASSO-Cox model to the slide-level feature
table and classifies each slide into a low-/high-risk group at the locked
cutoff.

    TIGERS = sum_i ( coefficient_i * transform_i(feature_i) )   (i = 1 .. 9)
    high risk  if  TIGERS >= cutoff   (cutoff = 1.8, locked)
    low  risk  otherwise

The model specification lives in tigers_model/locked_coefficients.json. The
nine feature names and their LASSO coefficients are transcribed verbatim from
Table 2 of the manuscript; each feature entry carries:
    display_name — manuscript / Table 2 label
    column       — exact column header to look up in the input feature table
    coefficient  — locked LASSO-Cox coefficient (Table 2)
    mean, std    — per-feature standardization parameters (used only when the
                   spec's "standardization" field is "zscore"; null otherwise)

Standardization: the spec-level "standardization" field selects how each raw
feature is transformed before the coefficient is applied:
    "none"   -> transform_i(x) = x                       (raw-scale scoring)
    "zscore" -> transform_i(x) = (x - mean_i) / std_i    (requires mean/std)

The Table 2 coefficient magnitudes (1e-4 .. 3.55) are consistent with raw-scale
scoring, and the reference cutoff of 1.8 reproduces on that scale, so the
released spec ships with "standardization": "none". If the locked model was
fitted on standardized features, set "standardization": "zscore" and provide
per-feature mean/std (these are not reported in the manuscript and must be
confirmed by the corresponding authors).

Usage (via main.py):
    python main.py score --features_csv ./slide_features.csv \
                         --output_csv ./tigers_scores.csv

Standalone:
    python F6_TIGERSScore.py --features_csv ./slide_features.csv \
                             --output_csv ./tigers_scores.csv \
                             --model_json tigers_model/locked_coefficients.json
"""

import os
import json
import argparse
import numpy as np
import pandas as pd

DEFAULT_MODEL_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "tigers_model", "locked_coefficients.json",
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(model_json_path: str = DEFAULT_MODEL_JSON) -> dict:
    """
    Load the locked model specification.

    Returns a dict with keys:
        cutoff          : float
        standardization : str   ("none" | "zscore")
        features        : list of feature entries
        feature_names   : list[str]   display names (for messages)
        columns         : list[str]   exact DataFrame column headers to look up
        coefficients    : list[float]
        means           : list[float|None]
        stds            : list[float|None]
    """
    if not os.path.isfile(model_json_path):
        raise FileNotFoundError(f"Model spec not found: {model_json_path}")

    with open(model_json_path, "r", encoding="utf-8") as fp:
        spec = json.load(fp)

    features = spec.get("features", [])
    if not features:
        raise ValueError(f"No features defined in {model_json_path}")

    # 'display_name' is the manuscript label; fall back to legacy 'name'.
    feature_names = [f.get("display_name") or f.get("name") for f in features]
    columns       = [f.get("column")      for f in features]
    coefficients  = [f.get("coefficient") for f in features]
    means         = [f.get("mean")        for f in features]
    stds          = [f.get("std")         for f in features]

    standardization = str(spec.get("standardization", "none")).lower()
    if standardization not in ("none", "zscore"):
        raise ValueError(
            f"Unsupported standardization '{standardization}' in {model_json_path}; "
            "expected 'none' or 'zscore'."
        )

    return {
        "cutoff":          float(spec.get("cutoff", 1.8)),
        "standardization": standardization,
        "features":        features,
        "feature_names":   feature_names,
        "columns":         columns,
        "coefficients":    coefficients,
        "means":           means,
        "stds":            stds,
        "spec":            spec,
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def compute_score(features_df: pd.DataFrame, model: dict) -> pd.DataFrame:
    """
    Compute the TIGERS score for every row of features_df.

    features_df must contain one column per model feature, addressed by the
    'column' field in the model spec. A 'sample' column, if present, is
    carried through to the output.

    Returns a dataframe with columns: sample (if present), TIGERS, risk_group.
    """
    feature_names   = model["feature_names"]
    columns         = model["columns"]
    coefficients    = model["coefficients"]
    means           = model["means"]
    stds            = model["stds"]
    standardization = model["standardization"]
    cutoff          = model["cutoff"]

    # --- Sanity check: the locked spec itself must be complete ---
    bad_cols  = [n for n, c in zip(feature_names, columns)      if c is None]
    bad_coefs = [n for n, c in zip(feature_names, coefficients) if c is None]
    if bad_cols:
        raise ValueError(
            "Model spec is missing a 'column' for: " + ", ".join(bad_cols)
        )
    if bad_coefs:
        raise ValueError(
            "Model spec is missing a 'coefficient' for: " + ", ".join(bad_coefs)
        )
    if standardization == "zscore":
        bad_std = [n for n, m, s in zip(feature_names, means, stds)
                   if m is None or s is None]
        if bad_std:
            raise ValueError(
                "standardization='zscore' requires per-feature 'mean' and 'std' "
                "for every feature; missing for: " + ", ".join(bad_std)
                + ".\nThese values are not reported in the manuscript and must "
                  "be supplied by the corresponding authors."
            )

    # --- All required columns must exist in the input table ---
    missing_cols = [col for col in columns if col not in features_df.columns]
    if missing_cols:
        raise ValueError(
            "Feature table is missing required columns:\n  "
            + "\n  ".join(missing_cols)
            + "\n\nExpected column headers are listed in "
              "tigers_model/locked_coefficients.json (the 'column' field of "
              "each feature)."
        )

    X    = features_df[columns].to_numpy(dtype=np.float64)
    beta = np.asarray(coefficients, dtype=np.float64)

    if standardization == "zscore":
        mu    = np.asarray(means, dtype=np.float64)
        sigma = np.asarray(stds,  dtype=np.float64)
        X = (X - mu) / sigma

    scores = X @ beta

    out = pd.DataFrame()
    if "sample" in features_df.columns:
        out["sample"] = features_df["sample"].values
    out["TIGERS"]     = scores
    out["risk_group"] = np.where(scores >= cutoff, "high", "low")
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def fun6(features_csv: str, output_csv: str,
         model_json_path: str = DEFAULT_MODEL_JSON) -> pd.DataFrame:
    """
    Load features + model, compute TIGERS scores, and write them to output_csv.
    """
    model = load_model(model_json_path)
    print(f"Loaded model: {len(model['feature_names'])} features, "
          f"cutoff={model['cutoff']}, "
          f"standardization={model['standardization']}")

    features_df = pd.read_csv(features_csv)
    scores_df = compute_score(features_df, model)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    scores_df.to_csv(output_csv, index=False)

    n_high = int((scores_df["risk_group"] == "high").sum())
    n_low = int((scores_df["risk_group"] == "low").sum())
    print(f"Saved TIGERS scores: {output_csv} "
          f"({len(scores_df)} samples: {n_high} high-risk, {n_low} low-risk)")
    return scores_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute TIGERS risk scores from slide-level features"
    )
    parser.add_argument("--features_csv", required=True,
                        help="Slide-level feature table from F5_AggregateFeatures")
    parser.add_argument("--output_csv", required=True,
                        help="Path to write TIGERS scores")
    parser.add_argument("--model_json", default=DEFAULT_MODEL_JSON,
                        help="Path to locked_coefficients.json")
    args = parser.parse_args()

    fun6(args.features_csv, args.output_csv, model_json_path=args.model_json)
