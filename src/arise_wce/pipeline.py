from __future__ import annotations

import difflib
import random
from pathlib import Path
from typing import Any

import pandas as pd

from .domain import TaskSpec
from .prompts import (
    SYSTEM,
    evidence_prompt,
    generation_prompt,
    logic_translation_prompt,
    refinement_prompt,
    repair_prompt,
)
from .state import EvidenceRecord, RefineState, VerificationResult, load_refine_state, save_refine_state
from .verification import rules_from_model, validate_rules
from .vlm import VLM


def normalize_hypotheses(values: object) -> list[str]:
    if not isinstance(values, list):
        return []
    result: list[str] = []
    for value in values:
        if isinstance(value, dict):
            value = value.get("finding_rule") or value.get("hypothesis") or value.get("text") or ""
        text = " ".join(str(value).strip().split())
        if text and text.casefold() not in {item.casefold() for item in result}:
            result.append(text)
    return result


def hypothesis_similarity(left: list[str], right: list[str]) -> float:
    left_text = "\n".join(left).casefold()
    right_text = "\n".join(right).casefold()
    return difflib.SequenceMatcher(None, left_text, right_text).ratio()


def load_support_manifest(path: str | Path) -> list[dict[str, str]]:
    import json

    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, list):
        raise ValueError("A support manifest must be a JSON list.")
    output = []
    for item in values:
        if not isinstance(item, dict) or "image_path" not in item or "label" not in item:
            raise ValueError("Every support item must have image_path and label.")
        image_path = Path(item["image_path"])
        if not image_path.is_absolute():
            image_path = (manifest_path.parent / image_path).resolve()
        output.append({"image_path": str(image_path), "label": str(item["label"]), "frame": item.get("frame", image_path.name)})
    return output


def build_balanced_support_set(
    image_dir: str | Path,
    labels_csv: str | Path,
    task: TaskSpec,
    *,
    per_class: int = 1,
    seed: int = 7,
    frame_column: str = "Frame",
    label_column: str = "Label",
) -> list[dict[str, str]]:
    frame = pd.read_csv(labels_csv)
    missing = {frame_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    image_dir = Path(image_dir)
    randomizer = random.Random(seed)
    support: list[dict[str, str]] = []
    normalized_source = (
        frame[label_column]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(" ", "", regex=False)
        .str.replace("_", "-", regex=False)
        .replace({"U+10": "U>10", "U>10MM": "U>10", "U3-10MM": "U3-10", "U3–10": "U3-10"})
    )
    frame = frame.assign(_task_label=normalized_source.map(task.source_label_map))
    for label in task.labels:
        rows = frame[frame["_task_label"] == label].to_dict("records")
        randomizer.shuffle(rows)
        selected = 0
        for row in rows:
            image_path = image_dir / str(row[frame_column]).strip()
            if not image_path.exists():
                continue
            support.append({"image_path": str(image_path), "label": label, "frame": image_path.name})
            selected += 1
            if selected == per_class:
                break
        if selected < per_class:
            raise ValueError(f"Requested {per_class} support images for {label}, found {selected} on disk.")
    return support


def generate_hypotheses(vlm: VLM, task: TaskSpec) -> list[str]:
    result = vlm.complete_json(system=SYSTEM, prompt=generation_prompt(task), temperature=0.2, max_tokens=1200)
    hypotheses = normalize_hypotheses(result.get("hypotheses"))
    if not hypotheses:
        raise ValueError("The model returned no usable hypotheses.")
    return hypotheses


def summarize_evidence(vlm: VLM, task: TaskSpec, sample: dict[str, str], hypotheses: list[str]) -> EvidenceRecord:
    image_path = Path(sample["image_path"])
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    if sample["label"] not in task.labels:
        raise ValueError(f"Support label {sample['label']!r} is not valid for task {task.name!r}.")
    result = vlm.complete_json(
        system=SYSTEM,
        prompt=evidence_prompt(task, sample["label"], hypotheses),
        image_path=image_path,
        temperature=0.2,
        max_tokens=900,
    )
    controlled = set(task.controlled_findings)
    observed = [str(item) for item in result.get("observed_findings", []) if str(item) in controlled]
    return EvidenceRecord(
        frame=sample.get("frame", image_path.name),
        label=sample["label"],
        observed_findings=observed,
        supporting_evidence=[str(item) for item in result.get("supporting_evidence", [])],
        contradicting_evidence=[str(item) for item in result.get("contradicting_evidence", [])],
        ambiguous_evidence=[str(item) for item in result.get("ambiguous_evidence", [])],
        summary=str(result.get("summary", "")),
        image_path=str(image_path),
    )


def refine_hypotheses(vlm: VLM, task: TaskSpec, current: list[str], evidence: list[EvidenceRecord]) -> tuple[list[str], list[str]]:
    result = vlm.complete_json(
        system=SYSTEM,
        prompt=refinement_prompt(task, current, evidence),
        temperature=0.2,
        max_tokens=1400,
    )
    hypotheses = normalize_hypotheses(result.get("hypotheses"))
    if not hypotheses:
        raise ValueError("The refinement response contained no hypotheses.")
    changes = [str(item) for item in result.get("changes", [])]
    return hypotheses, changes


def verify_hypotheses(vlm: VLM, task: TaskSpec, hypotheses: list[str]) -> VerificationResult:
    result = vlm.complete_json(
        system="Translate diagnostic rules into the requested controlled JSON without adding clinical claims.",
        prompt=logic_translation_prompt(task, hypotheses),
        temperature=0.0,
        max_tokens=1600,
    )
    rules = rules_from_model(result.get("rules"))
    if not rules:
        return VerificationResult(ok=False, conflicts=[{"type": "no_logic_rules"}], rules=[])
    return validate_rules(rules, task)


def verify_and_repair(
    vlm: VLM,
    task: TaskSpec,
    hypotheses: list[str],
    *,
    max_repairs: int = 2,
) -> tuple[list[str], VerificationResult, list[dict[str, Any]]]:
    current = list(hypotheses)
    repair_history: list[dict[str, Any]] = []
    verification = verify_hypotheses(vlm, task, current)
    for attempt in range(1, max_repairs + 1):
        if verification.ok:
            break
        response = vlm.complete_json(
            system=SYSTEM,
            prompt=repair_prompt(task, current, verification.conflicts),
            temperature=0.1,
            max_tokens=1400,
        )
        repaired = normalize_hypotheses(response.get("hypotheses"))
        if not repaired:
            break
        repair_history.append(
            {
                "attempt": attempt,
                "conflicts": verification.conflicts,
                "changes": [str(item) for item in response.get("changes", [])],
                "before": current,
                "after": repaired,
            }
        )
        current = repaired
        verification = verify_hypotheses(vlm, task, current)
    verification.repair_attempts = len(repair_history)
    return current, verification, repair_history


def run_refinement(
    *,
    vlm: VLM,
    task: TaskSpec,
    support_examples: list[dict[str, str]],
    output_path: str | Path,
    initial_hypotheses: list[str] | None = None,
    convergence_threshold: float = 0.96,
    patience: int = 2,
    max_repairs: int = 2,
    resume: bool = False,
    metadata: dict[str, Any] | None = None,
) -> RefineState:
    """Run S1-S4 and checkpoint the JSON state after every support image."""
    output_path = Path(output_path)
    if resume and output_path.exists():
        state = load_refine_state(output_path)
        if state.task != task.name:
            raise ValueError(f"Checkpoint task {state.task!r} does not match requested task {task.name!r}.")
        if state.provider != vlm.provider or state.model != vlm.model:
            raise ValueError(
                "Refusing to mix model provenance while resuming: "
                f"checkpoint={state.provider}/{state.model}, requested={vlm.provider}/{vlm.model}."
            )
        current = list(state.refined_hypotheses)
        start_index = len(state.evidence_memory)
        if start_index > len(support_examples):
            raise ValueError("The checkpoint contains more support steps than the supplied support set.")
    else:
        initial = normalize_hypotheses(initial_hypotheses) if initial_hypotheses else generate_hypotheses(vlm, task)
        if not initial:
            initial = list(task.initial_hypotheses)
        logical_only, initial_verification, initial_repairs = verify_and_repair(
            vlm, task, initial, max_repairs=max_repairs
        )
        state = RefineState(
            task=task.name,
            provider=vlm.provider,
            model=vlm.model,
            initial_hypotheses=initial,
            initial_verified_hypotheses=logical_only,
            refined_hypotheses=initial,
            verification=initial_verification,
            config={
                "convergence_threshold": convergence_threshold,
                "patience": patience,
                "max_repairs": max_repairs,
                "support_size": len(support_examples),
                "initial_repair_history": initial_repairs,
                "run_metadata": metadata or {},
            },
        )
        current = list(initial)
        start_index = 0
        save_refine_state(state, output_path)

    stable_count = 0
    for index, sample in enumerate(support_examples[start_index:], start=start_index + 1):
        old = list(current)
        evidence = summarize_evidence(vlm, task, sample, current)
        state.evidence_memory.append(evidence)
        proposed, changes = refine_hypotheses(vlm, task, current, state.evidence_memory)
        current, verification, repairs = verify_and_repair(vlm, task, proposed, max_repairs=max_repairs)
        similarity = hypothesis_similarity(old, current)
        stable_count = stable_count + 1 if similarity >= convergence_threshold else 0
        state.refined_hypotheses = current
        state.verification = verification
        state.history.append(
            {
                "step": index,
                "frame": evidence.frame,
                "label": evidence.label,
                "old_hypotheses": old,
                "proposed_hypotheses": proposed,
                "new_hypotheses": current,
                "changes": changes,
                "similarity": similarity,
                "verification_ok": verification.ok,
                "conflicts": verification.conflicts,
                "repair_history": repairs,
            }
        )
        save_refine_state(state, output_path)
        if stable_count >= patience:
            break

    state.completed = True
    state.config["processed_support_examples"] = len(state.evidence_memory)
    state.config["converged"] = stable_count >= patience
    save_refine_state(state, output_path)
    return state
