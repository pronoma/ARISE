# Attached-notebook provenance

The expanded package was derived from the experimental behavior in the supplied notebooks, while removing Colab-only
mounts, duplicated helper cells, embedded credentials, and hard-coded Drive paths.

| Notebook | Behavior retained in the package |
| --- | --- |
| `ARISE_GPT5_4mini.ipynb` | Five-stage agent structure, controlled findings, and workflow aggregation |
| `WCE_endoscopy (2).ipynb` | Sequential evidence memory, convergence, repair hooks, state JSON, self-consistency ideas, and label derivations |
| `Endoscopy+classification.ipynb` | Generic proposal/verification/refinement/diagnosis controller |
| `01_gpt4o_gpt4omini_baselines.ipynb` | OpenAI-compatible baseline condition |
| `02_gpt_refine.ipynb` | GPT REFINE condition, few-shot manifests, lesion grouping, and resumable CSVs |
| `03_qwen2vl_2b_baseline.ipynb` | Local Qwen2-VL baseline adapter |
| `04_qwen2vl_2b_refine.ipynb` | Local Qwen2-VL REFINE condition |
| `05_gemini_baseline.ipynb` | Gemini OpenAI-compatible baseline adapter |
| `07_refine_component_ablation.ipynb` | Four-condition GPT component ablation |
| `08_gemini_refine_component_ablation.ipynb` | Gemini component ablation |
| `09_qwen2vl_refine_component_ablation.ipynb` | Qwen2-VL component ablation |
| `Data_analysis_refine.ipynb` | Task metrics, exact paired McNemar comparison, and result-driven plotting |

The notebooks themselves are not duplicated into this repository because several are large exploratory files with
repeated cells. Their reusable behavior is represented by tested modules and explicit commands instead.
