from __future__ import annotations

from itertools import combinations
from typing import Iterable

from .domain import TaskSpec
from .state import LogicRule, VerificationResult


MUTUALLY_EXCLUSIVE_FEATURES = (
    ("intact_surface", "mucosal_break"),
    ("normal_mucosa", "mucosal_break"),
    ("normal_mucosa", "depressed_lesion"),
    ("intact_villi", "enlarged_villi"),
)


def _literal_parts(literal: str) -> tuple[str, bool]:
    value = literal.strip().lower()
    if value.startswith("not_"):
        return value[4:], False
    return value, True


def _compatible_without_z3(left: LogicRule, right: LogicRule) -> bool:
    assignments: dict[str, bool] = {}
    for literal in [*left.when_all, *right.when_all]:
        feature, value = _literal_parts(literal)
        if feature in assignments and assignments[feature] != value:
            return False
        assignments[feature] = value
    for first, second in MUTUALLY_EXCLUSIVE_FEATURES:
        if assignments.get(first) is True and assignments.get(second) is True:
            return False
    return True


def _rules_can_fire_together(left: LogicRule, right: LogicRule) -> tuple[bool, str]:
    try:
        from z3 import Bool, Not, Solver, sat
    except ImportError:
        return _compatible_without_z3(left, right), "literal-fallback"

    feature_names = {
        _literal_parts(literal)[0]
        for literal in [*left.when_all, *right.when_all]
    }
    for pair in MUTUALLY_EXCLUSIVE_FEATURES:
        feature_names.update(pair)
    variables = {name: Bool(name) for name in feature_names}
    solver = Solver()
    for first, second in MUTUALLY_EXCLUSIVE_FEATURES:
        solver.add(Not(variables[first] & variables[second]))
    for literal in [*left.when_all, *right.when_all]:
        feature, positive = _literal_parts(literal)
        solver.add(variables[feature] if positive else Not(variables[feature]))
    return solver.check() == sat, "z3"


def validate_rules(rules: Iterable[LogicRule], task: TaskSpec) -> VerificationResult:
    rules = list(rules)
    conflicts: list[dict] = []
    allowed_features = set(task.controlled_findings)

    for rule in rules:
        if rule.then not in task.labels:
            conflicts.append({"type": "invalid_label", "rule_id": rule.rule_id, "then": rule.then})
        positive: set[str] = set()
        negative: set[str] = set()
        for literal in rule.when_all:
            feature, value = _literal_parts(literal)
            if feature not in allowed_features:
                conflicts.append({"type": "invalid_feature", "rule_id": rule.rule_id, "feature": literal})
            (positive if value else negative).add(feature)
        internal = sorted(positive & negative)
        if internal:
            conflicts.append({"type": "self_contradiction", "rule_id": rule.rule_id, "features": internal})

    backend = "z3"
    for left, right in combinations(rules, 2):
        if left.then == right.then:
            continue
        overlaps, backend = _rules_can_fire_together(left, right)
        if overlaps:
            conflicts.append(
                {
                    "type": "overlapping_conclusions",
                    "rules": [left.rule_id, right.rule_id],
                    "conclusions": [left.then, right.then],
                    "left_when_all": left.when_all,
                    "right_when_all": right.when_all,
                }
            )
    return VerificationResult(ok=not conflicts, conflicts=conflicts, rules=rules, backend=backend)


def rules_from_model(value: object) -> list[LogicRule]:
    if not isinstance(value, list):
        return []
    rules: list[LogicRule] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            continue
        when_all = item.get("when_all", [])
        if not isinstance(when_all, list):
            when_all = []
        rules.append(
            LogicRule(
                rule_id=str(item.get("rule_id") or f"H{index}"),
                when_all=[str(literal).strip().lower() for literal in when_all if str(literal).strip()],
                then=str(item.get("then", "")).strip(),
                source_hypothesis=str(item.get("source_hypothesis", "")).strip(),
            )
        )
    return rules
