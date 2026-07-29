# coding=utf-8
"""
test_scoring.py — end-to-end check of the TIGERS scoring step.

Loads the released locked model spec, scores the synthetic demo feature table
in examples/, and asserts the result matches the committed expected output.
Requires only numpy and pandas.

Run:
    python tests/test_scoring.py     # exits 0 on success, 1 on failure
"""

import os
import sys

import numpy as np
import pandas as pd

# Make the repository root importable when run as `python tests/test_scoring.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from F6_TIGERSScore import load_model, compute_score

EXAMPLES = os.path.join(REPO_ROOT, "examples")
DEMO_INPUT = os.path.join(EXAMPLES, "demo_slide_features.csv")
DEMO_EXPECTED = os.path.join(EXAMPLES, "demo_tigers_scores.expected.csv")


def main() -> int:
    model = load_model()

    # Spec sanity: exactly nine features, all columns and coefficients present.
    assert len(model["features"]) == 9, (
        f"expected 9 features in the locked model, found {len(model['features'])}"
    )
    assert all(c is not None for c in model["columns"]), "a feature is missing 'column'"
    assert all(c is not None for c in model["coefficients"]), "a feature is missing 'coefficient'"

    features_df = pd.read_csv(DEMO_INPUT)
    scores = compute_score(features_df, model)

    expected = pd.read_csv(DEMO_EXPECTED)

    # Align on sample id
    merged = scores.merge(expected, on="sample", suffixes=("_got", "_exp"))
    assert len(merged) == len(expected), "sample mismatch between output and expected"

    ok = True
    for _, r in merged.iterrows():
        score_ok = np.isclose(r["TIGERS_got"], r["TIGERS_exp"], atol=1e-6)
        group_ok = r["risk_group_got"] == r["risk_group_exp"]
        status = "PASS" if (score_ok and group_ok) else "FAIL"
        if not (score_ok and group_ok):
            ok = False
        print(
            f"[{status}] {r['sample']}: "
            f"TIGERS got={r['TIGERS_got']:.5f} exp={r['TIGERS_exp']:.5f}, "
            f"risk got={r['risk_group_got']} exp={r['risk_group_exp']}"
        )

    print("\nAll scoring checks PASSED." if ok else "\nSome scoring checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
