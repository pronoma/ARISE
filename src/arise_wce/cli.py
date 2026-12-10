from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from .domain import get_task
from .inference import normalize_label, run_dataset
from .metrics import paired_mcnemar, score_arise_run, task_metrics
from .pipeline import build_balanced_support_set, load_support_manifest, normalize_hypotheses, run_refinement
from .state import load_refine_state
from .vlm import OpenAICompatibleVLM, QwenVLM


def _add_provider_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=("openai", "gemini", "qwen"), required=True)
    parser.add_argument("--model", required=True, help="Exact model identifier used for the run.")
    parser.add_argument("--api-key-env", help="Environment variable containing the API key.")
    parser.add_argument("--base-url", help="Custom OpenAI-compatible endpoint.")


def _make_vlm(args: argparse.Namespace):
    if args.provider == "qwen":
        return QwenVLM(model=args.model)
    env_name = args.api_key_env or ("GEMINI_API_KEY" if args.provider == "gemini" else "OPENAI_API_KEY")
    api_key = os.getenv(env_name)
    if not api_key:
        raise SystemExit(f"Missing API key. Set {env_name} or pass --api-key-env.")
    base_url = args.base_url
    if args.provider == "gemini" and not base_url:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    return OpenAICompatibleVLM(api_key=api_key, model=args.model, base_url=base_url, provider=args.provider)


def _load_initial(path: str | None) -> list[str] | None:
    if not path:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if isinstance(value, dict):
        value = value.get("hypotheses") or value.get("initial_hypotheses")
    hypotheses = normalize_hypotheses(value)
    if not hypotheses:
        raise SystemExit("The initial-hypotheses JSON contained no usable rules.")
    return hypotheses


def _generate(args: argparse.Namespace) -> None:
    task = get_task(args.task)
    if args.support_manifest:
        support = load_support_manifest(args.support_manifest)
        for item in support:
            item["label"] = normalize_label(item["label"], task)
            if item["label"] not in task.labels:
                raise SystemExit(f"Unsupported support label for {task.name}: {item['label']}")
        selection_metadata = {
            "selection": "manifest",
            "support_manifest": str(Path(args.support_manifest).resolve()),
        }
    else:
        if not args.image_dir or not args.labels_csv:
            raise SystemExit("Use --support-manifest, or provide both --image-dir and --labels-csv.")
        support = build_balanced_support_set(
            args.image_dir,
            args.labels_csv,
            task,
            per_class=args.per_class,
            seed=args.seed,
            frame_column=args.frame_column,
            label_column=args.label_column,
        )
        selection_metadata = {
            "selection": "balanced_csv",
            "image_dir": str(Path(args.image_dir).resolve()),
            "labels_csv": str(Path(args.labels_csv).resolve()),
            "per_class": args.per_class,
            "seed": args.seed,
            "frame_column": args.frame_column,
            "label_column": args.label_column,
        }
    state = run_refinement(
        vlm=_make_vlm(args),
        task=task,
        support_examples=support,
        output_path=args.output,
        initial_hypotheses=_load_initial(args.initial_hypotheses),
        convergence_threshold=args.convergence_threshold,
        patience=args.patience,
        max_repairs=args.max_repairs,
        resume=args.resume,
        metadata=selection_metadata,
    )
    print(
        json.dumps(
            {
                "output": str(Path(args.output).resolve()),
                "hypotheses": len(state.refined_hypotheses),
                "support_examples": len(state.evidence_memory),
                "verification_ok": bool(state.verification and state.verification.ok),
                "completed": state.completed,
            },
            indent=2,
        )
    )


def _run(args: argparse.Namespace) -> None:
    task = get_task(args.task)
    hypotheses = None
    if args.state:
        state = load_refine_state(args.state)
        if state.task != task.name:
            raise SystemExit(f"State task {state.task!r} does not match requested task {task.name!r}.")
        if not args.allow_unverified_state and (not state.verification or not state.verification.ok):
            raise SystemExit("The state did not pass S4 verification. Inspect it or pass --allow-unverified-state.")
        hypotheses = state.refined_hypotheses
    destination = run_dataset(
        vlm=_make_vlm(args),
        task=task,
        image_dir=args.image_dir,
        labels_csv=args.labels_csv,
        output_csv=args.output,
        hypotheses=hypotheses,
        icl_manifest=args.icl_manifest,
        max_icl_examples=args.max_icl_examples,
        limit=args.limit,
        frame_column=args.frame_column,
        label_column=args.label_column,
    )
    print(json.dumps(task_metrics(destination, task), indent=2))


def _ablate(args: argparse.Namespace) -> None:
    task = get_task(args.task)
    state = load_refine_state(args.state)
    if state.task != task.name:
        raise SystemExit(f"State task {state.task!r} does not match requested task {task.name!r}.")
    variants = {
        "base_vlm": [],
        "static_hypotheses": list(task.initial_hypotheses),
        "logical_verification_only": state.initial_verified_hypotheses or state.initial_hypotheses,
        "full_refine": state.refined_hypotheses,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vlm = _make_vlm(args)
    summary = {}
    for name, hypotheses in variants.items():
        output = output_dir / f"{name}.csv"
        run_dataset(
            vlm=vlm,
            task=task,
            image_dir=args.image_dir,
            labels_csv=args.labels_csv,
            output_csv=output,
            hypotheses=hypotheses,
            icl_manifest=args.icl_manifest,
            max_icl_examples=args.max_icl_examples,
            limit=args.limit,
            frame_column=args.frame_column,
            label_column=args.label_column,
        )
        summary[name] = task_metrics(output, task)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _score(args: argparse.Namespace) -> None:
    task = get_task(args.task)
    state = load_refine_state(args.state)
    if state.task != task.name:
        raise SystemExit(f"State task {state.task!r} does not match requested task {task.name!r}.")
    result = score_arise_run(
        result_csv=args.results,
        task=task,
        state=state,
        baseline_csv=args.baseline,
    )
    payload = json.dumps(result, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


def _compare(args: argparse.Namespace) -> None:
    print(json.dumps(paired_mcnemar(baseline_csv=args.baseline, refine_csv=args.refine), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arise-wce", description="Run the ARISE WCE experimental pipeline.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate the checkpointed refined-hypotheses JSON artifact.")
    _add_provider_arguments(generate)
    generate.add_argument("--task", default="lesion6")
    generate.add_argument("--image-dir")
    generate.add_argument("--labels-csv")
    generate.add_argument("--support-manifest")
    generate.add_argument("--initial-hypotheses")
    generate.add_argument("--output", required=True)
    generate.add_argument("--per-class", type=int, default=1)
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--convergence-threshold", type=float, default=0.96)
    generate.add_argument("--patience", type=int, default=2)
    generate.add_argument("--max-repairs", type=int, default=2)
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--frame-column", default="Frame")
    generate.add_argument("--label-column", default="Label")
    generate.set_defaults(handler=_generate)

    run = subparsers.add_parser("run", help="Run a baseline or refined diagnosis experiment.")
    _add_provider_arguments(run)
    run.add_argument("--task", default="lesion6")
    run.add_argument("--image-dir", required=True)
    run.add_argument("--labels-csv", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--state", help="Refined JSON; omit for the baseline condition.")
    run.add_argument("--allow-unverified-state", action="store_true")
    run.add_argument("--icl-manifest")
    run.add_argument("--max-icl-examples", type=int, default=0)
    run.add_argument("--limit", type=int)
    run.add_argument("--frame-column", default="Frame")
    run.add_argument("--label-column", default="Label")
    run.set_defaults(handler=_run)

    ablate = subparsers.add_parser("ablate", help="Run base/static/logical-only/full-REFINE component ablations.")
    _add_provider_arguments(ablate)
    ablate.add_argument("--task", default="lesion6")
    ablate.add_argument("--image-dir", required=True)
    ablate.add_argument("--labels-csv", required=True)
    ablate.add_argument("--state", required=True)
    ablate.add_argument("--output-dir", required=True)
    ablate.add_argument("--icl-manifest")
    ablate.add_argument("--max-icl-examples", type=int, default=0)
    ablate.add_argument("--limit", type=int)
    ablate.add_argument("--frame-column", default="Frame")
    ablate.add_argument("--label-column", default="Label")
    ablate.set_defaults(handler=_ablate)

    score = subparsers.add_parser("score", help="Compute task, stage, agentic, and overall scores.")
    score.add_argument("--task", default="lesion6")
    score.add_argument("--results", required=True)
    score.add_argument("--state", required=True)
    score.add_argument("--baseline")
    score.add_argument("--output")
    score.set_defaults(handler=_score)

    compare = subparsers.add_parser("compare", help="Run an exact paired McNemar test.")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--refine", required=True)
    compare.set_defaults(handler=_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
