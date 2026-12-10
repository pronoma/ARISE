from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "1.0"


@dataclass
class EvidenceRecord:
    frame: str
    label: str
    observed_findings: list[str] = field(default_factory=list)
    supporting_evidence: list[str] = field(default_factory=list)
    contradicting_evidence: list[str] = field(default_factory=list)
    ambiguous_evidence: list[str] = field(default_factory=list)
    summary: str = ""
    image_path: str | None = None


@dataclass
class LogicRule:
    rule_id: str
    when_all: list[str]
    then: str
    source_hypothesis: str = ""


@dataclass
class VerificationResult:
    ok: bool
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    rules: list[LogicRule] = field(default_factory=list)
    backend: str = "z3"
    repair_attempts: int = 0


@dataclass
class RefineState:
    task: str
    model: str
    initial_hypotheses: list[str]
    refined_hypotheses: list[str]
    schema_version: str = SCHEMA_VERSION
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider: str = "openai"
    initial_verified_hypotheses: list[str] = field(default_factory=list)
    evidence_memory: list[EvidenceRecord] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    verification: VerificationResult | None = None
    config: dict[str, Any] = field(default_factory=dict)
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        self.updated_at = datetime.now(timezone.utc).isoformat()
        return asdict(self)


def _coerce_hypotheses(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    result: list[str] = []
    for value in values:
        if isinstance(value, str):
            text = value.strip()
        elif isinstance(value, dict):
            text = str(value.get("finding_rule") or value.get("hypothesis") or value.get("text") or "").strip()
        else:
            text = str(value).strip()
        if text and text not in result:
            result.append(text)
    return result


def state_from_dict(data: dict[str, Any]) -> RefineState:
    refined = _coerce_hypotheses(data.get("refined_hypotheses") or data.get("hypotheses"))
    if not refined and data.get("history"):
        last = data["history"][-1]
        if isinstance(last, dict):
            refined = _coerce_hypotheses(
                last.get("new_hypotheses") or last.get("refined_hypotheses") or last.get("hypotheses")
            )
    if not refined:
        raise ValueError(f"No refined hypotheses found. Available keys: {sorted(data)}")

    evidence = []
    for item in data.get("evidence_memory", []):
        if not isinstance(item, dict):
            continue
        normalized = dict(item)
        normalized.setdefault("frame", Path(str(normalized.get("image_path", "unknown"))).name)
        normalized.setdefault("label", "UNKNOWN")
        allowed = EvidenceRecord.__dataclass_fields__
        evidence.append(EvidenceRecord(**{key: value for key, value in normalized.items() if key in allowed}))

    verification = None
    raw_verification = data.get("verification")
    if isinstance(raw_verification, dict):
        rules = [LogicRule(**rule) for rule in raw_verification.get("rules", []) if isinstance(rule, dict)]
        verification = VerificationResult(
            ok=bool(raw_verification.get("ok")),
            conflicts=list(raw_verification.get("conflicts", [])),
            rules=rules,
            backend=str(raw_verification.get("backend", "z3")),
            repair_attempts=int(raw_verification.get("repair_attempts", 0)),
        )

    return RefineState(
        schema_version=str(data.get("schema_version", "legacy")),
        created_at=str(data.get("created_at", datetime.now(timezone.utc).isoformat())),
        updated_at=str(data.get("updated_at", datetime.now(timezone.utc).isoformat())),
        task=str(data.get("task", "lesion6")),
        provider=str(data.get("provider", "unknown")),
        model=str(data.get("model", "unknown")),
        initial_hypotheses=_coerce_hypotheses(data.get("initial_hypotheses")) or list(refined),
        initial_verified_hypotheses=_coerce_hypotheses(data.get("initial_verified_hypotheses")),
        refined_hypotheses=refined,
        evidence_memory=evidence,
        history=list(data.get("history", [])),
        verification=verification,
        config=dict(data.get("config", {})),
        completed=bool(data.get("completed", False)),
    )


def load_refine_state(path: str | Path) -> RefineState:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("A REFINE state file must contain a JSON object.")
    return state_from_dict(data)


def load_refined_hypotheses(path: str | Path) -> list[str]:
    return load_refine_state(path).refined_hypotheses


def save_refine_state(state: RefineState, path: str | Path) -> Path:
    """Atomically save a checkpoint so interrupted runs cannot leave partial JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = state.to_dict()
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return destination
