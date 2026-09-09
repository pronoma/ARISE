# ARISE WCE Notebooks

This package contains model-specific ARISE WCE notebooks and a shared helper module.

## Files

- `wce_clean_common.py`: shared Prompt A/Prompt B runners, parsers, Qwen loader, and ARISE scoring utilities.
- `01_gpt_arise_wce.ipynb`: GPT-4o/GPT-4o-mini baseline + REFINE + ARISE scores.
- `02_gemini_arise_wce.ipynb`: Gemini baseline + REFINE + ARISE scores.
- `03_qwen2vl_2b_arise_wce.ipynb`: Qwen2-VL-2B baseline + REFINE + ARISE scores.

## Tasks

- Prompt A: WCE pathology detection (`N` vs `P`).
- Prompt B: WCE six-lesion pathological classification (`AU`, `E`, `O`, `S`, `U3-10`, `U>10`).

## Scores

- `TASK = 0.25 * (accuracy + precision + recall + F1)`.
- `AGENTIC = 0.20*s1 + 0.30*s2 + 0.20*s3 + 0.20*s4 + 0.10*s5`.
- `OVERALL = 0.5*AGENTIC + 0.5*TASK`.

The W2 grounding and W4 verification scores are notebook-compatible proxies unless you later provide expert finding annotations and NLI translation fidelity.

## Colab Setup

Copy the whole folder to:

`/content/drive/MyDrive/Crohns_Dataset/DataCrohnIPI/arise_wce_notebooks`

The notebooks expect `wce_clean_common.py` to be in that folder.
