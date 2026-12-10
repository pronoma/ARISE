from arise_wce.domain import BINARY_TASK
from arise_wce.state import LogicRule
from arise_wce.verification import validate_rules


def test_disjoint_binary_rules_are_consistent():
    rules = [
        LogicRule("H1", ["intact_surface", "not_mucosal_break"], "N"),
        LogicRule("H2", ["mucosal_break"], "P"),
    ]
    assert validate_rules(rules, BINARY_TASK).ok


def test_overlapping_different_conclusions_are_reported():
    rules = [
        LogicRule("H1", ["diffuse_erythema"], "N"),
        LogicRule("H2", ["diffuse_erythema"], "P"),
    ]
    result = validate_rules(rules, BINARY_TASK)
    assert not result.ok
    assert any(conflict["type"] == "overlapping_conclusions" for conflict in result.conflicts)
