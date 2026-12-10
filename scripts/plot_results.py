"""Create a publication-ready task-score comparison from result CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from arise_wce.domain import get_task
from arise_wce.metrics import task_metrics


def parse_result(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=PATH for every --result value.")
    name, path = value.split("=", 1)
    return name.strip(), Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="lesion6")
    parser.add_argument("--result", action="append", type=parse_result, required=True, metavar="NAME=CSV")
    parser.add_argument("--metric", choices=("accuracy", "precision", "recall", "f1", "task_score"), default="accuracy")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    task = get_task(args.task)
    names = [name for name, _ in args.result]
    values = [task_metrics(path, task)[args.metric] for _, path in args.result]
    colors = ["#DD8452" if "refine" in name.casefold() or "arise" in name.casefold() else "#4C72B0" for name in names]

    figure, axis = plt.subplots(figsize=(9, max(4, 0.55 * len(names) + 1.5)), dpi=200)
    bars = axis.barh(names, values, color=colors)
    axis.set_xlim(0, 1.05)
    axis.set_xlabel(args.metric.replace("_", " ").title())
    axis.grid(axis="x", alpha=0.2)
    axis.bar_label(bars, fmt="%.3f", padding=4)
    figure.tight_layout()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    if output.suffix.lower() != ".pdf":
        figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
