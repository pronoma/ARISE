from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .domain import TaskSpec
from .state import RefineState


STAGE_WEIGHTS = {"s1": 0.20, "s2": 0.30, "s3": 0.20, "s4": 0.20, "s5": 0.10}


def task_metrics(csv_path: str | Path, task: TaskSpec) -> dict[str, float | int]:
    frame = pd.read_csv(csv_path)
    valid_truth = frame[frame["ground_truth"].isin(task.labels)].copy()
    y_true = valid_truth["ground_truth"]
    y_pred = valid_truth["prediction"]
    accuracy = accuracy_score(y_true, y_pred) if len(valid_truth) else 0.0
    if len(valid_truth) and task.positive_label:
        positive = task.positive_label
        truth_positive = y_true == positive
        pred_positive = y_pred == positive
        true_positive = int((truth_positive & pred_positive).sum())
        false_positive = int((~truth_positive & pred_positive).sum())
        false_negative = int((truth_positive & ~pred_positive).sum())
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    elif len(valid_truth):
        kwargs: dict[str, Any] = {"average": "macro", "zero_division": 0, "labels": list(task.labels)}
        precision = precision_score(y_true, y_pred, **kwargs)
        recall = recall_score(y_true, y_pred, **kwargs)
        f1 = f1_score(y_true, y_pred, **kwargs)
    else:
        precision = recall = f1 = 0.0
    return {
        "n": int(len(valid_truth)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "task_score": float((accuracy + precision + recall + f1) / 4),
        "invalid_predictions": int((~valid_truth["prediction"].isin(task.labels)).sum()),
    }


def _cited_rate(frame: pd.DataFrame) -> float:
    if "cited_hypotheses" not in frame.columns or frame.empty:
        return 0.0
    cited = 0
    for value in frame["cited_hypotheses"]:
        try:
            cited += bool(json.loads(value))
        except (TypeError, json.JSONDecodeError):
            cited += False
    return cited / len(frame)


def score_arise_run(
    *,
    result_csv: str | Path,
    task: TaskSpec,
    state: RefineState,
    baseline_csv: str | Path | None = None,
) -> dict[str, Any]:
    result = pd.read_csv(result_csv)
    task_result = task_metrics(result_csv, task)
    label_mentions = {
        label for label in task.labels if any(label.casefold() in hypothesis.casefold() for hypothesis in state.initial_hypotheses)
    }
    s1 = len(label_mentions) / len(task.labels)
    grounded = [record for record in state.evidence_memory if record.observed_findings]
    s2 = len(grounded) / max(len(state.evidence_memory), 1)
    if baseline_csv:
        base = task_metrics(baseline_csv, task)["task_score"]
        s3 = max(0.0, min(1.0, 0.5 + (task_result["task_score"] - base) / 2))
    else:
        s3 = 0.5
    s4 = 1.0 if state.verification and state.verification.ok else 0.0
    valid_rate = float(result["prediction"].isin(task.labels).mean()) if len(result) else 0.0
    s5 = 0.5 * valid_rate + 0.5 * _cited_rate(result)
    stages = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5}
    agentic = sum(STAGE_WEIGHTS[key] * value for key, value in stages.items())
    overall = 0.5 * agentic + 0.5 * float(task_result["task_score"])
    return {
        "task": task.name,
        "task_metrics": task_result,
        "stage_scores": stages,
        "weights": STAGE_WEIGHTS,
        "agentic_score": agentic,
        "overall_score": overall,
        "notes": [
            "s2 is a controlled-vocabulary observability proxy unless expert finding annotations are supplied.",
            "s3 defaults to 0.5 when no paired baseline CSV is supplied.",
        ],
    }


def paired_mcnemar(
    *,
    baseline_csv: str | Path,
    refine_csv: str | Path,
    frame_column: str = "Frame",
) -> dict[str, Any]:
    baseline = pd.read_csv(baseline_csv)[[frame_column, "prediction", "ground_truth"]]
    refine = pd.read_csv(refine_csv)[[frame_column, "prediction", "ground_truth"]]
    merged = baseline.merge(refine, on=frame_column, suffixes=("_baseline", "_refine"))
    consistent = merged["ground_truth_baseline"] == merged["ground_truth_refine"]
    merged = merged[consistent]
    base_correct = merged["prediction_baseline"] == merged["ground_truth_baseline"]
    refine_correct = merged["prediction_refine"] == merged["ground_truth_refine"]
    refine_only = int((~base_correct & refine_correct).sum())
    baseline_only = int((base_correct & ~refine_correct).sum())
    discordant = refine_only + baseline_only
    if discordant:
        tail = sum(math.comb(discordant, k) for k in range(min(refine_only, baseline_only) + 1)) / (2**discordant)
        p_value = min(1.0, 2 * tail)
    else:
        p_value = 1.0
    return {
        "paired_n": int(len(merged)),
        "both_correct": int((base_correct & refine_correct).sum()),
        "refine_only_correct": refine_only,
        "baseline_only_correct": baseline_only,
        "neither_correct": int((~base_correct & ~refine_correct).sum()),
        "exact_mcnemar_p": p_value,
    }
