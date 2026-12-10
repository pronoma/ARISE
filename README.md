# ARISE: Adaptive Image-Grounded Reasoning for WCE

This repository contains a reproducible, script-first implementation of the ARISE wireless capsule endoscopy (WCE)
workflow described in the paper, plus the original model notebooks. The expanded code consolidates the attached GPT,
Gemini, Qwen2-VL, REFINE, component-ablation, and analysis notebooks into one shared package.

The five implemented stages are:

1. S1 — generate image-checkable diagnostic hypotheses.
2. S2 — summarize controlled, image-grounded evidence from a labeled support set.
3. S3 — refine the hypothesis state from accumulated evidence until convergence.
4. S4 — translate hypotheses to controlled logic, verify them, and repair conflicts.
5. S5 — diagnose query images using the verified hypothesis state.

The most important missing artifact in the original repository is now explicit:
[`scripts/generate_refined_hypotheses.py`](scripts/generate_refined_hypotheses.py) creates the refined-hypotheses JSON
that every downstream REFINE experiment consumes. It checkpoints after every support image, records the complete
evidence and repair history, and remains compatible with the older `refine_stage3_wce_state.json` notebook format.

## Repository layout

```text
src/arise_wce/
  domain.py          task definitions and controlled findings
  pipeline.py        S1-S4 controller and convergence loop
  verification.py    controlled rule translation checks and Z3 overlap detection
  state.py           versioned, atomic JSON checkpoint format
  vlm.py             OpenAI, Gemini-compatible, and local Qwen2-VL adapters
  inference.py       resumable baseline and REFINE dataset runs
  metrics.py         task, agentic, overall, and paired McNemar metrics
  cli.py             command-line interface
scripts/
  generate_refined_hypotheses.py
  run_experiment.py
  run_component_ablation.py
  plot_results.py
docs/
  DATA_LAYOUT.md
  NOTEBOOK_PROVENANCE.md
  REFINED_STATE_SCHEMA.md
tests/               offline tests with a fake VLM
```

The original compact notebooks and `wce_clean_common.py` remain at the repository root for backward compatibility.
The CLI covers the paper's WCE pathology, ulceration, and six-lesion tasks; it also retains the attached notebook's
exploratory three-group lesion experiment as `--task grouped3`.

## Install

```bash
python -m venv .venv
python -m pip install -e ".[dev,analysis]"
```

For local Qwen2-VL runs:

```bash
python -m pip install -e ".[qwen]"
```

Set credentials through the environment; do not put keys in notebooks or committed files.

```bash
export OPENAI_API_KEY="..."
export GEMINI_API_KEY="..."
```

PowerShell equivalents use `$env:OPENAI_API_KEY = "..."`.

## 1. Create the refined-hypotheses JSON

Select one support image per class deterministically from the label CSV:

```bash
python scripts/generate_refined_hypotheses.py \
  --provider openai \
  --model YOUR_VISION_MODEL \
  --task lesion6 \
  --image-dir data/images \
  --labels-csv data/CrohnIPI_labels.csv \
  --per-class 1 \
  --seed 7 \
  --output checkpoints/refine_stage3_wce_state.json
```

For exact paper reproduction, provide a committed support manifest instead of reselecting examples:

```bash
python scripts/generate_refined_hypotheses.py \
  --provider gemini \
  --model YOUR_GEMINI_VISION_MODEL \
  --task binary \
  --support-manifest manifests/binary_support.json \
  --output checkpoints/binary_refine_state.json
```

Use `--resume` to continue an interrupted checkpoint. See [the state schema](docs/REFINED_STATE_SCHEMA.md).

## 2. Run paired baseline and REFINE experiments

Baseline (no state file):

```bash
python scripts/run_experiment.py \
  --provider openai --model YOUR_VISION_MODEL --task lesion6 \
  --image-dir data/images --labels-csv data/CrohnIPI_labels.csv \
  --output results/baseline.csv
```

REFINE uses the saved state:

```bash
python scripts/run_experiment.py \
  --provider openai --model YOUR_VISION_MODEL --task lesion6 \
  --image-dir data/images --labels-csv data/CrohnIPI_labels.csv \
  --state checkpoints/refine_stage3_wce_state.json \
  --output results/refine.csv
```

Pass `--icl-manifest manifests/lesion6_support.json --max-icl-examples 6` to reproduce the attached few-shot runs.
Results append one image at a time and resume by `Frame`.

## 3. Run component ablations

```bash
python scripts/run_component_ablation.py \
  --provider openai --model YOUR_VISION_MODEL --task lesion6 \
  --image-dir data/images --labels-csv data/CrohnIPI_labels.csv \
  --state checkpoints/refine_stage3_wce_state.json \
  --output-dir results/ablation
```

This runs the four conditions used in the attached ablation notebooks: base VLM, static hypotheses, logical
verification only, and full evidence-conditioned REFINE.

## 4. Score and compare

```bash
arise-wce score \
  --task lesion6 \
  --results results/refine.csv \
  --baseline results/baseline.csv \
  --state checkpoints/refine_stage3_wce_state.json \
  --output results/refine_scores.json

arise-wce compare --baseline results/baseline.csv --refine results/refine.csv
```

Task score is the mean of accuracy, precision, recall, and F1. Agentic weights are `0.20, 0.30, 0.20, 0.20,
0.10`; overall score is the mean of agentic and task scores. The code clearly labels grounding and refinement values
that remain proxies when expert finding annotations or a paired baseline are unavailable.

## Mapping from the attached notebooks

| Attached work | Consolidated location |
| --- | --- |
| GPT/Gemini/Qwen baselines and REFINE runs | `vlm.py`, `inference.py`, `run_experiment.py` |
| `WCE_endoscopy (2).ipynb` sequential REFINE state writer | `pipeline.py`, `state.py`, `generate_refined_hypotheses.py` |
| GPT/Gemini/Qwen component ablations | `run_component_ablation.py` |
| analysis metrics and McNemar test | `metrics.py`, `arise-wce score`, `arise-wce compare` |
| publication accuracy/task-score plots | `scripts/plot_results.py` |
| original shared notebook utilities | retained as `wce_clean_common.py` |

See [the notebook provenance map](docs/NOTEBOOK_PROVENANCE.md) for all twelve attached files.

## Verification and reproducibility notes

- Support selection is seed-controlled, while a manifest records the exact images for strongest reproducibility.
- Every result CSV is resumable and stores the raw model JSON.
- The refined state records model/provider provenance, evidence, convergence, logic translation, conflicts, and repairs.
- No dataset, credentials, or generated paper result is committed by default.
- The repository currently has no declared software license; the paper's publication license should not be assumed to
  license the code.

Run the offline checks with:

```bash
pytest
```

Paper: <https://arxiv.org/abs/2610.04777>
