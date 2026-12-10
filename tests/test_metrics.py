import pandas as pd

from arise_wce.metrics import paired_mcnemar


def test_paired_mcnemar_aligns_by_frame(tmp_path):
    baseline = tmp_path / "baseline.csv"
    refine = tmp_path / "refine.csv"
    pd.DataFrame(
        {
            "Frame": ["a.jpg", "b.jpg", "c.jpg"],
            "prediction": ["N", "N", "P"],
            "ground_truth": ["N", "P", "P"],
        }
    ).to_csv(baseline, index=False)
    pd.DataFrame(
        {
            "Frame": ["c.jpg", "a.jpg", "b.jpg"],
            "prediction": ["P", "N", "P"],
            "ground_truth": ["P", "N", "P"],
        }
    ).to_csv(refine, index=False)
    result = paired_mcnemar(baseline_csv=baseline, refine_csv=refine)
    assert result["paired_n"] == 3
    assert result["refine_only_correct"] == 1
    assert result["baseline_only_correct"] == 0
