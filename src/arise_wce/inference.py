from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .domain import TaskSpec
from .pipeline import load_support_manifest
from .prompts import SYSTEM, diagnosis_prompt
from .vlm import VLM


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def normalize_label(value: object, task: TaskSpec) -> str:
    raw = str(value or "").strip().replace('"', "").replace("'", "")
    compact = raw.upper().replace(" ", "").replace("_", "-")
    aliases = {
        "NORMAL": "N",
        "NON-PATHOLOGICAL": "N",
        "NONPATHOLOGICAL": "N",
        "PATHOLOGICAL": "P",
        "ABNORMAL": "P",
        "U+10": "U>10",
        "U>10MM": "U>10",
        "U3-10MM": "U3-10",
        "U3–10": "U3-10",
    }
    normalized = aliases.get(compact, compact)
    mapped = task.source_label_map.get(normalized, normalized)
    return mapped if mapped in task.labels else "INVALID"


def _few_shot_examples(manifest: str | Path | None, task: TaskSpec, maximum: int) -> list[dict[str, Any]]:
    if not manifest or maximum <= 0:
        return []
    items = load_support_manifest(manifest)[:maximum]
    examples = []
    for item in items:
        label = normalize_label(item["label"], task)
        if label not in task.labels:
            continue
        examples.append(
            {
                "image_path": item["image_path"],
                "prompt": "Classify this labeled support example using the required JSON schema.",
                "response": {"prediction": label, "cited_hypotheses": [], "visible_evidence": []},
            }
        )
    return examples


def classify_image(
    *,
    vlm: VLM,
    task: TaskSpec,
    image_path: str | Path,
    hypotheses: list[str] | None = None,
    examples: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    hypotheses = hypotheses or []
    response = vlm.complete_json(
        system=SYSTEM,
        prompt=diagnosis_prompt(task, hypotheses, include_hypotheses=bool(hypotheses)),
        image_path=image_path,
        examples=examples,
        temperature=temperature,
        max_tokens=500,
    )
    prediction = normalize_label(response.get("prediction"), task)
    cited = response.get("cited_hypotheses", [])
    if not isinstance(cited, list):
        cited = []
    visible = response.get("visible_evidence", [])
    if not isinstance(visible, list):
        visible = []
    return {
        "prediction": prediction,
        "cited_hypotheses": [str(item) for item in cited],
        "visible_evidence": [str(item) for item in visible],
        "raw_response": response,
    }


def run_dataset(
    *,
    vlm: VLM,
    task: TaskSpec,
    image_dir: str | Path,
    labels_csv: str | Path,
    output_csv: str | Path,
    hypotheses: list[str] | None = None,
    icl_manifest: str | Path | None = None,
    max_icl_examples: int = 0,
    limit: int | None = None,
    frame_column: str = "Frame",
    label_column: str = "Label",
) -> Path:
    labels = pd.read_csv(labels_csv)
    missing = {frame_column, label_column} - set(labels.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    truth = {
        Path(str(row[frame_column])).name: normalize_label(row[label_column], task)
        for _, row in labels.iterrows()
    }
    image_dir = Path(image_dir)
    candidates = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    candidates = [path for path in candidates if truth.get(path.name) in task.labels]
    if limit is not None:
        candidates = candidates[:limit]

    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    processed: set[str] = set()
    if destination.exists():
        existing = pd.read_csv(destination)
        if "Frame" in existing.columns:
            processed = set(existing["Frame"].astype(str))
    examples = _few_shot_examples(icl_manifest, task, max_icl_examples)

    for image_path in candidates:
        if image_path.name in processed:
            continue
        result = classify_image(
            vlm=vlm,
            task=task,
            image_path=image_path,
            hypotheses=hypotheses,
            examples=examples,
        )
        ground_truth = truth.get(image_path.name, "UNKNOWN")
        row = {
            "Frame": image_path.name,
            "prediction": result["prediction"],
            "ground_truth": ground_truth,
            "is_correct": result["prediction"] == ground_truth,
            "valid_format": result["prediction"] in task.labels,
            "cited_hypotheses": json.dumps(result["cited_hypotheses"]),
            "visible_evidence": json.dumps(result["visible_evidence"]),
            "model": vlm.model,
            "provider": vlm.provider,
            "condition": "refine" if hypotheses else "baseline",
            "raw_json": json.dumps(result["raw_response"]),
        }
        pd.DataFrame([row]).to_csv(destination, mode="a", header=not destination.exists(), index=False)
    return destination
