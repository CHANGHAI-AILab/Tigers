# TIGERS scoring example

A minimal, runnable example for the TIGERS scoring step (Step 5). It requires
only `numpy` and `pandas` — no WSI, model weights, or GPU.

## Files

- `demo_slide_features.csv` — two synthetic samples with all nine model input
  columns (headers match the `column` fields in
  `../tigers_model/locked_coefficients.json`). Values are illustrative, not
  from real patients.
- `demo_tigers_scores.expected.csv` — the expected TIGERS score and risk group
  for each sample (one high-risk, one low-risk at the locked cutoff of 1.8).

## Run

```bash
# from the repository root
python main.py score \
    --features_csv=examples/demo_slide_features.csv \
    --output_csv=examples/demo_tigers_scores.out.csv
```

Then compare `examples/demo_tigers_scores.out.csv` with
`examples/demo_tigers_scores.expected.csv`, or run the automated check:

```bash
python tests/test_scoring.py
```

## How the expected scores are derived

The scores use the raw-scale formula with the Table 2 coefficients
(`"standardization": "none"`):

```
TIGERS = Σ coefficient_i × feature_i
```

For `DEMO_HIGH_001` this evaluates to 3.8349 (≥ 1.8 → high); for
`DEMO_LOW_002` it evaluates to 1.49275 (< 1.8 → low).
