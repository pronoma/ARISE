import base64
import gc
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd

BINARY_WCE_LABELS = ["N", "P"]
PATHO_WCE_LABELS = ["AU", "E", "O", "S", "U3-10", "U>10"]
PATHOLOGICAL_LABELS = set(PATHO_WCE_LABELS)

PATHO_LABEL_DESCRIPTIONS = {
    "AU": "Aphthoid ulceration: small focal epithelial break, often with a white or yellow base and red halo, otherwise near-normal mucosa.",
    "E": "Erythema: redness or hyperemia with intact mucosal surface and no clear ulcer crater or white ulcer base.",
    "O": "Edema: swollen, enlarged, or engorged villi/mucosa with a mostly continuous surface.",
    "S": "Stenosis: clear luminal narrowing, tunnel-like passage, obstructive constriction, or capsule-facing stenotic opening.",
    "U3-10": "Ulceration between 3 mm and 10 mm: depressed mucosal loss with whitish base, larger than aphthoid but not extensive.",
    "U>10": "Ulceration greater than 10 mm: large or extensive depressed mucosal loss with whitish base involving a broad region.",
}

SHORT_BINARY_HYPOTHESES = [
    "Choose N when mucosa is continuous, relatively uniform, and has no definite focal lesion.",
    "Do not classify shadows, fluid, bubbles, debris, poor illumination, or scattered pale artifacts as P unless there is a definite mucosal abnormality.",
    "Choose P for a definite mucosal break, depressed lesion, white/yellow ulcer base, red halo, abnormal diffuse redness, swelling, or narrowed lumen.",
    "If the image is ambiguous and no focal abnormality is clearly visible, choose N.",
]

SHORT_PATHO_HYPOTHESES = [
    "Use an ulcer-first rule: a depressed mucosal defect, white/yellow ulcer base, erosion, crater, or clear surface loss supports AU, U3-10, or U>10 rather than E or O.",
    "Choose AU for a small aphthoid focal lesion with minimal epithelial loss, often with white base and red halo.",
    "Choose U3-10 when the ulcer is larger than aphthoid but still focal and limited.",
    "Choose U>10 when the ulcerated/white-base region is broad, extensive, or occupies a large visible part of the frame.",
    "Choose E when redness is dominant and the mucosal surface is intact without ulcer crater or white base.",
    "Choose O when swelling/enlarged villi are dominant and the surface is continuous without ulcer base or crater.",
    "Choose S only when luminal narrowing is the dominant finding; do not use S for folds, bubbles, blur, shadow, or ulceration alone.",
]


def encode_image_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def image_payload(base64_image, detail="low"):
    return {"url": f"data:image/jpeg;base64,{base64_image}", "detail": detail}


def hypothesis_state_text(hypotheses):
    if not hypotheses:
        return "None."
    return "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hypotheses))


def load_refined_hypotheses(json_path):
    with open(json_path, "r") as f:
        state = json.load(f)
    if "refined_hypotheses" in state:
        return state["refined_hypotheses"]
    if "hypotheses" in state:
        return state["hypotheses"]
    if "history" in state and state["history"]:
        last = state["history"][-1]
        if "new_hypotheses" in last:
            return last["new_hypotheses"]
    raise KeyError(f"Could not find hypotheses in JSON. Keys: {list(state.keys())}")


def make_manual_icl_examples(image_folder, examples):
    out = []
    for ex in examples:
        item = dict(ex)
        item["image_path"] = str(Path(image_folder) / item["frame"])
        out.append(item)
    return out


def normalize_binary_wce_label(label):
    if label is None:
        return "UNKNOWN"
    text = str(label).strip().replace('"', "").replace("'", "").replace("{", "").replace("}", "")
    text = text.strip(" .,:;`")
    upper = text.upper().replace("_", "-")
    compact = upper.replace(" ", "").replace("/", "-")
    compact = compact.replace("U+10", "U>10").replace("U>10MM", "U>10")
    compact = compact.replace("U3_10", "U3-10").replace("U3-10MM", "U3-10")
    if compact in {
        "N",
        "NORMAL",
        "NORMAL-APPEARING",
        "NON-PATHOLOGIC",
        "NONPATHOLOGIC",
        "NON-PATHOLOGICAL",
        "NONPATHOLOGICAL",
        "NEGATIVE",
    }:
        return "N"
    if compact in {
        "P",
        "PATHOLOGICAL",
        "PATHOLOGIC",
        "ABNORMAL",
        "DISEASED",
        "POSITIVE",
        "LESION",
        "LESIONAL",
    }:
        return "P"
    if compact in PATHOLOGICAL_LABELS:
        return "P"
    if any(
        x in upper
        for x in [
            "PATHOLOG",
            "ABNORMAL",
            "ULCER",
            "ERYTHEMA",
            "EDEMA",
            "STENOSIS",
            "LESION",
            "MUCOSAL BREAK",
            "WHITE BASE",
            "YELLOW BASE",
            "RED HALO",
            "SWELLING",
            "NARROW",
            "DEPRESSION",
            "DEPRESSED",
        ]
    ):
        return "P"
    if any(x in upper for x in ["NORMAL", "NON-PATHOLOG", "NONPATHOLOG", "NO PATHOLOG", "NO ABNORMAL"]):
        return "N"
    tokens = [t for t in re.split(r"[;,|/\s]+", compact) if t]
    if any(t in PATHOLOGICAL_LABELS for t in tokens):
        return "P"
    if tokens and all(t == "N" for t in tokens):
        return "N"
    return "UNKNOWN"


def normalize_patho_wce_label(label):
    if label is None:
        return "UNKNOWN"
    text = str(label).strip().replace('"', "").replace("'", "").replace("{", "").replace("}", "")
    upper = text.upper().replace(" ", "")
    upper = upper.replace("U+10", "U>10").replace("U>10MM", "U>10")
    upper = upper.replace("U3_10", "U3-10").replace("U3-10MM", "U3-10")
    if upper in {"N", "NORMAL", "NP", "NONPATHOLOGIC", "NON-PATHOLOGIC"}:
        return "N"
    if upper in PATHO_WCE_LABELS:
        return upper
    raw = str(label).upper()
    patterns = [
        ("U>10", r"U\s*(>|PLUS|\+)\s*10"),
        ("U3-10", r"U\s*3\s*[-_–]\s*10"),
        ("AU", r"\bAU\b"),
        ("E", r"\bE\b"),
        ("O", r"\bO\b"),
        ("S", r"\bS\b"),
    ]
    for norm, pat in patterns:
        if re.search(pat, raw):
            return norm
    return "UNKNOWN"


def parse_binary_prediction(raw):
    raw = str(raw or "").strip()
    patterns = [
        r'"classification"\s*:\s*"([^"]+)"',
        r"'classification'\s*:\s*'([^']+)'",
        r"classification\s*:\s*([^\n,}]+)",
        r"final\s*classification\s*:\s*([^\n,}]+)",
        r"final\s*label\s*:\s*([^\n,}]+)",
        r"label\s*:\s*([^\n,}]+)",
    ]
    for pat in patterns:
        match = re.search(pat, raw, flags=re.IGNORECASE)
        if match:
            label = normalize_binary_wce_label(match.group(1))
            if label in BINARY_WCE_LABELS:
                return label
    candidates = re.findall(r"\b(N|P)\b", raw, flags=re.IGNORECASE)
    if candidates:
        label = normalize_binary_wce_label(candidates[-1])
        if label in BINARY_WCE_LABELS:
            return label
    label = normalize_binary_wce_label(raw)
    return label if label in BINARY_WCE_LABELS else "INVALID"


def parse_patho_prediction(raw):
    raw = str(raw or "").strip()
    patterns = [
        r'"classification"\s*:\s*"([^"]+)"',
        r"'classification'\s*:\s*'([^']+)'",
        r"classification\s*:\s*([^\n,}]+)",
        r"final\s*classification\s*:\s*([^\n,}]+)",
        r"label\s*:\s*([^\n,}]+)",
    ]
    for pat in patterns:
        match = re.search(pat, raw, flags=re.IGNORECASE)
        if match:
            label = normalize_patho_wce_label(match.group(1))
            if label in PATHO_WCE_LABELS:
                return label
    candidates = re.findall(
        r"U\s*>\s*10|U\s*\+\s*10|U\s*3\s*[-_–]\s*10|\bAU\b|\bE\b|\bO\b|\bS\b",
        raw,
        flags=re.IGNORECASE,
    )
    if candidates:
        label = normalize_patho_wce_label(candidates[-1])
        if label in PATHO_WCE_LABELS:
            return label
    return "INVALID"


def load_ground_truth(gt_csv, task):
    df = pd.read_csv(gt_csv)
    frame_col = next((c for c in ["Frame", "frame", "filename", "file", "image", "image_name"] if c in df.columns), None)
    label_col = next((c for c in ["Label", "label", "ground_truth", "GT", "gt"] if c in df.columns), None)
    if frame_col is None or label_col is None:
        raise ValueError(f"Could not find frame/label columns. Found: {list(df.columns)}")
    gt = {}
    for _, row in df.iterrows():
        fname = os.path.basename(str(row[frame_col]))
        gt[fname] = normalize_binary_wce_label(row[label_col]) if task == "binary" else normalize_patho_wce_label(row[label_col])
    return gt


def list_image_files(input_folder):
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
    return [f for f in os.listdir(input_folder) if f.lower().endswith(valid_extensions)]


def filtered_image_files_for_task(input_folder, gt_map, task, limit=None):
    files = list_image_files(input_folder)
    if task == "patho":
        files = [f for f in files if gt_map.get(f, "UNKNOWN") in PATHO_WCE_LABELS]
    if limit is not None:
        files = files[:limit]
    return files


def get_processed_files(output_csv):
    if os.path.exists(output_csv):
        df = pd.read_csv(output_csv)
        if "Frame" in df.columns:
            return set(df["Frame"].astype(str))
    return set()


def safe_write_row(output_csv, row):
    pd.DataFrame([row]).to_csv(output_csv, mode="a", header=not os.path.exists(output_csv), index=False)


def get_retry_sleep_seconds(error, attempt):
    text = str(error)
    match = re.search(r"try again in ([0-9.]+)s", text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1)) + 5.0
    if "429" in text or "rate_limit" in text.lower():
        return 20.0 * (attempt + 1)
    return 5.0 * (attempt + 1)


def extract_openai_compatible_text(response):
    try:
        msg = response.choices[0].message
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(item.get("text", ""))
                else:
                    text = getattr(item, "text", None)
                    if text:
                        parts.append(text)
            return "\n".join(parts).strip()
    except Exception:
        pass
    return ""


def build_prompt_a_text(refined_hypotheses=None, include_refine=False):
    rules = hypothesis_state_text(refined_hypotheses if include_refine else [])
    output_instruction = (
        "Return exactly two lines:\n"
        "classification: <N or P>\n"
        "hypothesis_id: <number of the supporting hypothesis, or NA>\n"
        "Do not return JSON. Do not include explanation."
        if include_refine
        else
        "Return exactly one line:\n"
        "classification: N\n"
        "or:\n"
        "classification: P\n"
        "Do not return JSON. Do not include explanation."
    )
    return f"""
You are a medical assistant specialized in wireless capsule endoscopy image classification.

Classify each WCE image into exactly one binary label:
N = normal-appearing / non-pathological frame.
P = pathological / abnormal frame.

Pathological includes aphthoid ulceration, ulceration, erythema, edema, stenosis, or any focal mucosal break, depressed lesion, white/yellow ulcer base, red halo, abnormal redness, swelling, narrowed lumen, or clear mucosal abnormality.

Supporting rules:
{rules}

Decision rules:
1. Choose N only when mucosa appears normal, continuous, with preserved villi and no focal abnormality.
2. Choose P if there is any visible abnormality, even if the exact subtype is uncertain.
3. Do not output a subtype. Output only N or P.

{output_instruction}
""".strip()


def build_prompt_b_text(refined_hypotheses=None, include_refine=False):
    label_text = "\n".join(f"{k} = {v}" for k, v in PATHO_LABEL_DESCRIPTIONS.items())
    rules = hypothesis_state_text(refined_hypotheses if include_refine else SHORT_PATHO_HYPOTHESES)
    output_instruction = (
        "Return exactly two lines:\n"
        "classification: <AU or E or O or S or U3-10 or U>10>\n"
        "hypothesis_id: <number of the supporting hypothesis, or NA>\n"
        "Do not return JSON. Do not include explanation."
        if include_refine
        else
        "Return exactly one line:\n"
        "classification: <AU or E or O or S or U3-10 or U>10>\n"
        "Do not return JSON. Do not include explanation."
    )
    return f"""
You are a medical assistant specialized in wireless capsule endoscopy image classification.

This image is already considered pathological. Do not choose N.
Classify the pathological subtype into exactly one of these labels:
{label_text}

Supporting rules:
{rules}

Decision hierarchy:
1. Do not classify as N.
2. If there is mucosal break, depression, white/yellow ulcer base, erosion, or crater, choose an ulcer subtype: AU, U3-10, or U>10.
3. Choose AU for a small aphthoid focal lesion with minimal epithelial loss.
4. Choose U3-10 for a moderate focal ulcer with depressed mucosal loss and whitish base.
5. Choose U>10 for a large or extensive ulcer occupying a broad region.
6. Choose E for redness with intact surface and no ulcer base.
7. Choose O for swelling/enlarged villi with continuous surface and no ulcer base.
8. Choose S only when luminal narrowing is the dominant finding.

{output_instruction}
""".strip()


def icl_assistant_text(ex, task):
    if task == "binary":
        return f"classification: {normalize_binary_wce_label(ex.get('label', ''))}"
    return f"classification: {normalize_patho_wce_label(ex.get('label', ''))}"


def parse_hypothesis_id(raw):
    raw = str(raw or "")
    patterns = [
        r"hypothesis[_\s-]*id\s*:\s*([0-9]+|NA|N/A|none)",
        r"supporting\s+hypothesis\s*:\s*([0-9]+|NA|N/A|none)",
        r"hypothesis\s*:\s*([0-9]+|NA|N/A|none)",
    ]
    for pat in patterns:
        match = re.search(pat, raw, flags=re.IGNORECASE)
        if not match:
            continue
        value = match.group(1).strip().upper()
        if value in {"NA", "N/A", "NONE"}:
            return None
        try:
            return int(value)
        except ValueError:
            return None
    return None


def api_classify_once(
    client,
    model,
    image_path,
    task,
    refined_hypotheses=None,
    icl_examples=None,
    include_refine=False,
    max_icl_examples=0,
    temperature=0.0,
    image_detail="low",
    max_retries=5,
):
    icl_examples = icl_examples or []
    selected_examples = icl_examples[:max_icl_examples] if max_icl_examples is not None else icl_examples
    prompt = build_prompt_a_text(refined_hypotheses, include_refine) if task == "binary" else build_prompt_b_text(refined_hypotheses, include_refine)
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    for ex in selected_examples:
        ex_label = normalize_binary_wce_label(ex.get("label", "")) if task == "binary" else normalize_patho_wce_label(ex.get("label", ""))
        if task == "binary" and ex_label not in BINARY_WCE_LABELS:
            continue
        if task == "patho" and ex_label not in PATHO_WCE_LABELS:
            continue
        ex_image_path = ex["image_path"]
        if not Path(ex_image_path).exists():
            print(f"[ICL warning] Missing example image: {ex_image_path}")
            continue
        ex_b64 = encode_image_base64(ex_image_path)
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "In-context example. Return only the classification line."},
                    {"type": "image_url", "image_url": image_payload(ex_b64, detail=image_detail)},
                ],
            }
        )
        messages.append({"role": "assistant", "content": [{"type": "text", "text": icl_assistant_text(ex, task)}]})
    query_b64 = encode_image_base64(image_path)
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Classify this query image. Return exactly one classification line."},
                {"type": "image_url", "image_url": image_payload(query_b64, detail=image_detail)},
            ],
        }
    )
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=128)
            raw = extract_openai_compatible_text(response)
            if not raw:
                try:
                    raw = response.model_dump_json(indent=2)
                except Exception:
                    raw = str(response)
            label = parse_binary_prediction(raw) if task == "binary" else parse_patho_prediction(raw)
            return {
                "label": label,
                "raw_response": raw,
                "n_icl_examples": len(selected_examples),
                "model": model,
                "used_hypothesis_id": parse_hypothesis_id(raw),
            }
        except Exception as e:
            wait_s = get_retry_sleep_seconds(e, attempt)
            print(f"[retry {attempt + 1}/{max_retries}] {e}")
            print(f"Sleeping {wait_s:.1f}s before retry...")
            time.sleep(wait_s)
    return {"label": "ERROR", "raw_response": "", "n_icl_examples": len(selected_examples), "model": model, "used_hypothesis_id": None}


def process_api_dataset(
    input_folder,
    output_csv,
    gt_csv,
    client,
    model,
    task,
    refined_hypotheses=None,
    icl_examples=None,
    include_refine=False,
    max_icl_examples=0,
    image_detail="low",
    limit=None,
):
    gt_task = "binary" if task == "binary" else "patho"
    gt_map = load_ground_truth(gt_csv, task=gt_task)
    image_files = filtered_image_files_for_task(input_folder, gt_map, task=gt_task, limit=limit)
    processed = get_processed_files(output_csv)
    print(f"Total candidates: {len(image_files)} | already processed: {len(processed)}")
    total = 0
    correct = 0
    for i, filename in enumerate(image_files, start=1):
        if filename in processed:
            continue
        image_path = os.path.join(input_folder, filename)
        result = api_classify_once(
            client,
            model,
            image_path,
            task,
            refined_hypotheses=refined_hypotheses,
            icl_examples=icl_examples,
            include_refine=include_refine,
            max_icl_examples=max_icl_examples,
            image_detail=image_detail,
        )
        pred = result["label"]
        true = gt_map.get(filename, "UNKNOWN")
        valid_labels = BINARY_WCE_LABELS if task == "binary" else PATHO_WCE_LABELS
        is_correct = bool(true in valid_labels and pred == true)
        if true in valid_labels:
            total += 1
            correct += int(is_correct)
        row = {
            "Frame": filename,
            ("prediction_binary" if task == "binary" else "prediction"): pred,
            ("ground_truth_binary" if task == "binary" else "ground_truth"): true,
            "is_correct": is_correct,
            "valid_format": pred in valid_labels,
            "n_icl_examples": result.get("n_icl_examples", 0),
            "used_hypothesis_id": result.get("used_hypothesis_id"),
            "model": model,
            "raw_json": json.dumps(result),
        }
        safe_write_row(output_csv, row)
        print(f"[{i}/{len(image_files)}] {filename}: pred={pred} true={true}")
    if total:
        print(f"Accuracy this run: {correct / total:.4f}")
    print("Saved to:", output_csv)


def evaluate_results(csv_path, task):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

    df = pd.read_csv(csv_path)
    label_col = "ground_truth_binary" if task == "binary" else "ground_truth"
    pred_col = "prediction_binary" if task == "binary" else "prediction"
    labels = BINARY_WCE_LABELS if task == "binary" else PATHO_WCE_LABELS
    df_eval = df[df[label_col].isin(labels) & df[pred_col].isin(labels)].copy()
    print(f"Evaluating {len(df_eval)} valid rows from {len(df)} total rows")
    y_true = df_eval[label_col]
    y_pred = df_eval[pred_col]
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Balanced accuracy:", balanced_accuracy_score(y_true, y_pred))
    if task == "binary":
        print("Precision P:", precision_score(y_true, y_pred, pos_label="P", zero_division=0))
        print("Recall P:", recall_score(y_true, y_pred, pos_label="P", zero_division=0))
        print("F1 P:", f1_score(y_true, y_pred, pos_label="P", zero_division=0))
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print("\nConfusion matrix:")
    print(cm_df)
    print("\nInvalid/non-evaluable rows:", len(df) - len(df_eval))
    return cm_df


def qwen_load_model(model_name="Qwen/Qwen2-VL-2B-Instruct", min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28):
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_name, min_pixels=min_pixels, max_pixels=max_pixels)
    model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    print("Loaded", model_name)
    return processor, model


def qwen_image_item(image_path):
    return {"type": "image", "image": f"file://{Path(image_path).resolve()}"}


def qwen_classify_once(
    processor,
    model,
    image_path,
    task,
    refined_hypotheses=None,
    icl_examples=None,
    include_refine=False,
    max_icl_examples=0,
    max_new_tokens=64,
):
    import torch
    from qwen_vl_utils import process_vision_info

    icl_examples = icl_examples or []
    selected_examples = icl_examples[:max_icl_examples] if max_icl_examples is not None else icl_examples
    prompt = build_prompt_a_text(refined_hypotheses, include_refine) if task == "binary" else build_prompt_b_text(refined_hypotheses, include_refine)
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    for ex in selected_examples:
        ex_label = normalize_binary_wce_label(ex.get("label", "")) if task == "binary" else normalize_patho_wce_label(ex.get("label", ""))
        if task == "binary" and ex_label not in BINARY_WCE_LABELS:
            continue
        if task == "patho" and ex_label not in PATHO_WCE_LABELS:
            continue
        ex_image_path = ex["image_path"]
        if not Path(ex_image_path).exists():
            print(f"[ICL warning] Missing example image: {ex_image_path}")
            continue
        messages.append({"role": "user", "content": [{"type": "text", "text": "In-context example. Return only classification."}, qwen_image_item(ex_image_path)]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": icl_assistant_text(ex, task)}]})
    messages.append({"role": "user", "content": [{"type": "text", "text": "Classify this query image. Return exactly one classification line."}, qwen_image_item(image_path)]})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    raw = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    label = parse_binary_prediction(raw) if task == "binary" else parse_patho_prediction(raw)
    del inputs, generated_ids, generated_ids_trimmed, image_inputs, video_inputs
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "label": label,
        "raw_response": raw,
        "n_icl_examples": len(selected_examples),
        "used_hypothesis_id": parse_hypothesis_id(raw),
    }


def process_qwen_dataset(
    processor,
    model,
    input_folder,
    output_csv,
    gt_csv,
    task,
    refined_hypotheses=None,
    icl_examples=None,
    include_refine=False,
    max_icl_examples=0,
    limit=None,
):
    import torch

    gt_task = "binary" if task == "binary" else "patho"
    gt_map = load_ground_truth(gt_csv, task=gt_task)
    image_files = filtered_image_files_for_task(input_folder, gt_map, task=gt_task, limit=limit)
    processed = get_processed_files(output_csv)
    print(f"Total candidates: {len(image_files)} | already processed: {len(processed)}")
    total = 0
    correct = 0
    for i, filename in enumerate(image_files, start=1):
        if filename in processed:
            continue
        image_path = os.path.join(input_folder, filename)
        try:
            result = qwen_classify_once(
                processor,
                model,
                image_path,
                task,
                refined_hypotheses=refined_hypotheses,
                icl_examples=icl_examples,
                include_refine=include_refine,
                max_icl_examples=max_icl_examples,
            )
        except Exception as e:
            torch.cuda.empty_cache()
            gc.collect()
            result = {"label": "ERROR", "raw_response": str(e), "n_icl_examples": max_icl_examples, "used_hypothesis_id": None}
        pred = result["label"]
        true = gt_map.get(filename, "UNKNOWN")
        valid_labels = BINARY_WCE_LABELS if task == "binary" else PATHO_WCE_LABELS
        is_correct = bool(true in valid_labels and pred == true)
        if true in valid_labels:
            total += 1
            correct += int(is_correct)
        row = {
            "Frame": filename,
            ("prediction_binary" if task == "binary" else "prediction"): pred,
            ("ground_truth_binary" if task == "binary" else "ground_truth"): true,
            "is_correct": is_correct,
            "valid_format": pred in valid_labels,
            "n_icl_examples": result.get("n_icl_examples", 0),
            "used_hypothesis_id": result.get("used_hypothesis_id"),
            "model": "Qwen/Qwen2-VL-2B-Instruct",
            "raw_json": json.dumps(result),
        }
        safe_write_row(output_csv, row)
        print(f"[{i}/{len(image_files)}] {filename}: pred={pred} true={true}")
    if total:
        print(f"Accuracy this run: {correct / total:.4f}")
    print("Saved to:", output_csv)


# ---------------------------------------------------------------------
# ARISE-style scoring utilities
# ---------------------------------------------------------------------

ARISE_STAGE_WEIGHTS = {
    "s1_hypothesis_generation": 0.20,
    "s2_grounding": 0.30,
    "s3_refinement": 0.20,
    "s4_verification": 0.20,
    "s5_final_diagnosis": 0.10,
}

CONTROLLED_FINDINGS = {
    "mucosal_break",
    "white_base",
    "yellow_base",
    "red_halo",
    "diffuse_redness",
    "erythema",
    "edema",
    "swelling",
    "enlarged_villi",
    "luminal_narrowing",
    "stenosis",
    "depression",
    "crater",
    "erosion",
    "continuous_surface",
    "normal_mucosa",
}

FINDING_PATTERNS = {
    "mucosal_break": [r"mucosal break", r"surface break", r"epithelial loss", r"broken surface"],
    "white_base": [r"white base", r"whitish base", r"pale base", r"white/yellow"],
    "yellow_base": [r"yellow base", r"yellowish base"],
    "red_halo": [r"red halo", r"erythematous halo"],
    "diffuse_redness": [r"diffuse red", r"reddish", r"redness", r"pink-red", r"red discoloration"],
    "erythema": [r"erythema", r"hyperemia"],
    "edema": [r"edema", r"oedema"],
    "swelling": [r"swollen", r"swelling", r"thickened", r"raised mucosa"],
    "enlarged_villi": [r"enlarged villi", r"engorged villi", r"villous"],
    "luminal_narrowing": [r"luminal narrowing", r"narrowed lumen", r"narrowed opening", r"central lumen", r"obstructive"],
    "stenosis": [r"stenosis", r"stenotic", r"stricture"],
    "depression": [r"depressed", r"depression"],
    "crater": [r"crater"],
    "erosion": [r"erosion", r"eroded"],
    "continuous_surface": [r"continuous", r"intact surface", r"smooth"],
    "normal_mucosa": [r"normal", r"uniform", r"no definite focal"],
}

EXPECTED_FINDINGS_BY_LABEL = {
    "N": {"continuous_surface", "normal_mucosa"},
    "P": {"mucosal_break", "white_base", "diffuse_redness", "swelling", "luminal_narrowing"},
    "AU": {"mucosal_break", "white_base", "red_halo"},
    "E": {"diffuse_redness", "erythema", "continuous_surface"},
    "O": {"edema", "swelling", "enlarged_villi", "continuous_surface"},
    "S": {"luminal_narrowing", "stenosis"},
    "U3-10": {"mucosal_break", "white_base", "depression"},
    "U>10": {"mucosal_break", "white_base", "depression"},
}


def extract_controlled_findings(text):
    text = str(text or "").lower()
    findings = set()
    for finding, patterns in FINDING_PATTERNS.items():
        if any(re.search(pat, text, flags=re.IGNORECASE) for pat in patterns):
            findings.add(finding)
    return findings


def compute_task_score(csv_path, task, average=None):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    df = pd.read_csv(csv_path)
    label_col = "ground_truth_binary" if task == "binary" else "ground_truth"
    pred_col = "prediction_binary" if task == "binary" else "prediction"
    labels = BINARY_WCE_LABELS if task == "binary" else PATHO_WCE_LABELS
    df_eval = df[df[label_col].isin(labels) & df[pred_col].isin(labels)].copy()
    if df_eval.empty:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "task_score": 0.0,
            "valid_rows": 0,
            "total_rows": len(df),
        }

    y_true = df_eval[label_col]
    y_pred = df_eval[pred_col]
    if average is None:
        average = "binary" if task == "binary" else "macro"
    metric_kwargs = {"zero_division": 0}
    if average == "binary":
        metric_kwargs["pos_label"] = "P"

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, **metric_kwargs)
    rec = recall_score(y_true, y_pred, average=average, **metric_kwargs)
    f1 = f1_score(y_true, y_pred, average=average, **metric_kwargs)
    task_score = 0.25 * (acc + prec + rec + f1)
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "task_score": float(task_score),
        "valid_rows": int(len(df_eval)),
        "total_rows": int(len(df)),
        "average": average,
    }


def score_w1_hypothesis_generation(hypotheses, labels):
    hypotheses = hypotheses or []
    text = "\n".join(hypotheses).upper()
    non_empty = 1.0 if len(hypotheses) > 0 else 0.0
    covered = 0
    for label in labels:
        label_u = label.upper()
        aliases = [label_u]
        if label == "P":
            aliases += ["PATHOLOG", "ABNORMAL", "LESION"]
        if label == "N":
            aliases += ["NORMAL", "NON-PATHOLOG"]
        if any(alias in text for alias in aliases):
            covered += 1
    coverage = covered / max(len(labels), 1)
    return {
        "score": 0.5 * (non_empty + coverage),
        "non_empty": non_empty,
        "per_label_coverage": coverage,
        "covered_labels": covered,
        "total_labels": len(labels),
    }


def score_w2_grounding(icl_examples, task):
    examples = icl_examples or []
    if not examples:
        return {
            "score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "observability": 0.0,
            "n_examples": 0,
            "note": "No support/evidence examples were provided.",
        }

    precisions = []
    recalls = []
    observabilities = []
    for ex in examples:
        label = normalize_binary_wce_label(ex.get("label")) if task == "binary" else normalize_patho_wce_label(ex.get("label"))
        expected = EXPECTED_FINDINGS_BY_LABEL.get(label, set())
        cited = extract_controlled_findings(ex.get("explanation", ""))
        overlap = cited & expected
        precisions.append(len(overlap) / max(len(cited), 1))
        recalls.append(len(overlap) / max(len(expected), 1))
        observabilities.append(min(1.0, len(cited) / 2.0))

    prec = sum(precisions) / len(precisions)
    rec = sum(recalls) / len(recalls)
    obs = sum(observabilities) / len(observabilities)
    score = 0.5 * prec + 0.4 * rec + 0.1 * obs
    return {
        "score": float(score),
        "precision": float(prec),
        "recall": float(rec),
        "observability": float(obs),
        "n_examples": len(examples),
        "note": "Proxy W2 score from manual ICL explanations; replace with expert finding annotations if available.",
    }


def score_w3_refinement(baseline_csv, refine_csv, task):
    if not baseline_csv or not refine_csv or not os.path.exists(baseline_csv) or not os.path.exists(refine_csv):
        return {
            "score": 0.0,
            "raw_accuracy_delta": 0.0,
            "baseline_accuracy": None,
            "refine_accuracy": None,
            "note": "Baseline/refine CSV pair unavailable.",
        }
    baseline = compute_task_score(baseline_csv, task)
    refined = compute_task_score(refine_csv, task)
    delta = refined["accuracy"] - baseline["accuracy"]
    return {
        "score": float(max(0.0, min(1.0, delta))),
        "raw_accuracy_delta": float(delta),
        "baseline_accuracy": baseline["accuracy"],
        "refine_accuracy": refined["accuracy"],
        "note": "ARISE W3 uses post-refinement minus pre-refinement accuracy; negative deltas are clipped to 0 for the aggregate process score.",
    }


def score_w4_verification(verify_ok=True, translation_fidelity=None):
    if translation_fidelity is not None:
        score = float(max(0.0, min(1.0, translation_fidelity)))
        return {"score": score, "verify_ok": bool(verify_ok), "translation_fidelity": score}
    return {
        "score": 1.0 if verify_ok else 0.0,
        "verify_ok": bool(verify_ok),
        "translation_fidelity": None,
        "note": "Proxy W4 score: 1 when the SMT/Z3 check is satisfiable or assumed verified, else 0.",
    }


def score_w5_final_diagnosis(csv_path, task, hypotheses=None, include_refine=True):
    df = pd.read_csv(csv_path)
    pred_col = "prediction_binary" if task == "binary" else "prediction"
    valid_labels = BINARY_WCE_LABELS if task == "binary" else PATHO_WCE_LABELS
    if df.empty:
        return {"score": 0.0, "valid_label_rate": 0.0, "hypothesis_grounding_rate": 0.0, "n_rows": 0}
    valid_label_rate = df[pred_col].isin(valid_labels).mean()
    if include_refine and hypotheses:
        max_id = len(hypotheses)
        if "used_hypothesis_id" in df.columns:
            hyp_ids = pd.to_numeric(df["used_hypothesis_id"], errors="coerce")
            grounding_rate = ((hyp_ids >= 1) & (hyp_ids <= max_id)).mean()
        else:
            grounding_rate = 0.0
    else:
        grounding_rate = 1.0 if not include_refine else 0.0
    return {
        "score": float(0.5 * valid_label_rate + 0.5 * grounding_rate),
        "valid_label_rate": float(valid_label_rate),
        "hypothesis_grounding_rate": float(grounding_rate),
        "n_rows": int(len(df)),
    }


def compute_arise_scores(
    result_csv,
    task,
    hypotheses=None,
    icl_examples=None,
    baseline_csv=None,
    verify_ok=True,
    translation_fidelity=None,
    include_refine=True,
    weights=None,
):
    labels = BINARY_WCE_LABELS if task == "binary" else PATHO_WCE_LABELS
    weights = weights or ARISE_STAGE_WEIGHTS
    task_metrics = compute_task_score(result_csv, task)
    s1 = score_w1_hypothesis_generation(hypotheses, labels)
    s2 = score_w2_grounding(icl_examples, task)
    s3 = score_w3_refinement(baseline_csv, result_csv, task)
    s4 = score_w4_verification(verify_ok=verify_ok, translation_fidelity=translation_fidelity)
    s5 = score_w5_final_diagnosis(result_csv, task, hypotheses=hypotheses, include_refine=include_refine)
    stage_scores = {
        "s1_hypothesis_generation": s1,
        "s2_grounding": s2,
        "s3_refinement": s3,
        "s4_verification": s4,
        "s5_final_diagnosis": s5,
    }
    agentic = sum(weights[k] * stage_scores[k]["score"] for k in weights)
    overall = 0.5 * agentic + 0.5 * task_metrics["task_score"]
    summary = {
        "task": task,
        "task_metrics": task_metrics,
        "stage_scores": stage_scores,
        "agentic_score": float(agentic),
        "overall_score": float(overall),
        "weights": weights,
        "notes": [
            "TASK = 0.25 * (accuracy + precision + recall + F1). Binary TASK uses P as the positive class; multiclass TASK uses macro averaging.",
            "W2 and W4 are notebook-compatible proxies unless expert finding annotations and NLI translation fidelity are supplied.",
        ],
    }
    print(json.dumps(summary, indent=2))
    return summary


def save_arise_scores(score_summary, output_json):
    with open(output_json, "w") as f:
        json.dump(score_summary, f, indent=2)
    print("Saved ARISE scores to:", output_json)
