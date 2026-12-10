from arise_wce.domain import BINARY_TASK, GROUPED_TASK, ULCERATION_TASK
from arise_wce.inference import normalize_label


def test_source_labels_are_derived_for_each_task():
    assert normalize_label("AU", BINARY_TASK) == "P"
    assert normalize_label("E", ULCERATION_TASK) == "NU"
    assert normalize_label("U>10", ULCERATION_TASK) == "U"
    assert normalize_label("O", GROUPED_TASK) == "INFLAMMATORY"
