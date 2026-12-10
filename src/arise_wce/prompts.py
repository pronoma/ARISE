from __future__ import annotations

import json

from .domain import TaskSpec
from .state import EvidenceRecord


SYSTEM = "You are an expert clinical vision-language assistant. Report only image-observable evidence and valid JSON."


def hypothesis_text(hypotheses: list[str]) -> str:
    return "\n".join(f"H{i}: {value}" for i, value in enumerate(hypotheses, start=1))


def generation_prompt(task: TaskSpec) -> str:
    return f"""
Task: {task.description}
Labels: {json.dumps(task.label_descriptions, indent=2)}
Controlled visual findings: {json.dumps(task.controlled_findings)}

Generate concise, image-checkable diagnostic hypotheses. Cover every label, avoid clinical history, and do not invent
citations. Return:
{{"hypotheses": ["rule 1", "rule 2", "..."]}}
""".strip()


def evidence_prompt(task: TaskSpec, label: str, hypotheses: list[str]) -> str:
    return f"""
Task: {task.description}
The support image's known label is {label!r}. Do not relabel it.
Current hypotheses:
{hypothesis_text(hypotheses)}

Identify only visible evidence, using these controlled findings when applicable:
{json.dumps(task.controlled_findings)}

Return:
{{
  "observed_findings": ["controlled_finding"],
  "supporting_evidence": ["short visible finding"],
  "contradicting_evidence": ["short visible finding"],
  "ambiguous_evidence": ["short visible finding"],
  "summary": "brief image-grounded summary"
}}
""".strip()


def refinement_prompt(task: TaskSpec, hypotheses: list[str], evidence: list[EvidenceRecord]) -> str:
    compact_evidence = [
        {
            "frame": item.frame,
            "label": item.label,
            "observed_findings": item.observed_findings,
            "supporting_evidence": item.supporting_evidence,
            "contradicting_evidence": item.contradicting_evidence,
            "ambiguous_evidence": item.ambiguous_evidence,
        }
        for item in evidence
    ]
    return f"""
Task: {task.description}
Labels: {json.dumps(task.label_descriptions, indent=2)}
Current hypotheses:
{hypothesis_text(hypotheses)}

Accumulated support-image evidence:
{json.dumps(compact_evidence, indent=2)}

Preserve supported rules, make over-broad rules more specific, remove repeatedly contradicted rules, and add a rule
only when support evidence warrants it. Keep the result concise and image-checkable.
Return:
{{"hypotheses": ["updated rule 1", "updated rule 2"], "changes": ["what changed and why"]}}
""".strip()


def logic_translation_prompt(task: TaskSpec, hypotheses: list[str]) -> str:
    return f"""
Translate each diagnostic hypothesis into a controlled propositional rule for consistency checking.
Allowed labels: {json.dumps(task.labels)}
Allowed positive features: {json.dumps(task.controlled_findings)}
A negated feature must use the exact form "not_<feature>", for example "not_mucosal_break".

Hypotheses:
{hypothesis_text(hypotheses)}

Return one rule per hypothesis when possible:
{{
  "rules": [
    {{"rule_id": "H1", "when_all": ["intact_surface", "not_mucosal_break"], "then": "N", "source_hypothesis": "..."}}
  ]
}}
""".strip()


def repair_prompt(task: TaskSpec, hypotheses: list[str], conflicts: list[dict]) -> str:
    return f"""
Task: {task.description}
Current hypotheses:
{hypothesis_text(hypotheses)}

The symbolic verifier found these overlapping or inconsistent rules:
{json.dumps(conflicts, indent=2)}

Repair only the conflicting hypotheses. Preserve supported clinical meaning, make antecedents mutually discriminative,
cover all labels, and keep claims image-checkable. Return:
{{"hypotheses": ["repaired rule 1", "repaired rule 2"], "changes": ["repair explanation"]}}
""".strip()


def diagnosis_prompt(task: TaskSpec, hypotheses: list[str], *, include_hypotheses: bool) -> str:
    context = hypothesis_text(hypotheses) if include_hypotheses else "No adaptive hypotheses (baseline condition)."
    return f"""
Task: {task.description}
Allowed labels: {json.dumps(task.label_descriptions, indent=2)}
Verified hypotheses:
{context}

Classify the query image. Cite the supporting hypothesis ID when adaptive hypotheses are supplied.
Return:
{{"prediction": "one allowed label", "cited_hypotheses": ["H1"], "visible_evidence": ["finding"]}}
""".strip()
