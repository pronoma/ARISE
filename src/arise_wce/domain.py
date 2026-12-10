from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    labels: tuple[str, ...]
    label_descriptions: dict[str, str]
    controlled_findings: tuple[str, ...]
    initial_hypotheses: tuple[str, ...]
    source_label_map: dict[str, str]
    positive_label: str | None = None


CONTROLLED_FINDINGS = (
    "normal_mucosa",
    "intact_surface",
    "intact_villi",
    "mucosal_break",
    "white_ulcer_base",
    "red_halo",
    "diffuse_erythema",
    "enlarged_villi",
    "luminal_narrowing",
    "depressed_lesion",
    "focal_lesion",
    "broad_ulceration",
)


BINARY_TASK = TaskSpec(
    name="binary",
    description="WCE pathological versus non-pathological frame classification.",
    labels=("N", "P"),
    positive_label="P",
    label_descriptions={
        "N": "Normal-appearing mucosa with an intact surface and no definite focal lesion.",
        "P": "Any definite mucosal abnormality, including ulceration, erythema, edema, or stenosis.",
    },
    controlled_findings=CONTROLLED_FINDINGS,
    source_label_map={
        "N": "N",
        "P": "P",
        "AU": "P",
        "E": "P",
        "O": "P",
        "S": "P",
        "U3-10": "P",
        "U>10": "P",
    },
    initial_hypotheses=(
        "Choose N when the mucosa is continuous and uniform with no definite focal abnormality.",
        "Choose P for a mucosal break, depressed lesion, white or yellow ulcer base, red halo, abnormal diffuse redness, swelling, or narrowed lumen.",
        "Do not treat bubbles, debris, shadows, or poor illumination as pathology without a visible mucosal abnormality.",
        "When the image is ambiguous and no focal abnormality is visible, choose N.",
    ),
)


LESION_TASK = TaskSpec(
    name="lesion6",
    description="Six-class classification of pathological WCE frames.",
    labels=("AU", "E", "O", "S", "U3-10", "U>10"),
    label_descriptions={
        "AU": "Aphthoid ulceration: small focal epithelial break, often with a white base and red halo.",
        "E": "Erythema: redness or hyperemia with an intact surface and no ulcer crater.",
        "O": "Edema: swollen or enlarged villi with a mostly continuous surface.",
        "S": "Stenosis: clear luminal narrowing or an obstructive tunnel-like opening.",
        "U3-10": "Ulceration 3-10 mm: focal depressed mucosal loss with a whitish base.",
        "U>10": "Ulceration greater than 10 mm: broad or extensive depressed mucosal loss with a whitish base.",
    },
    controlled_findings=CONTROLLED_FINDINGS,
    source_label_map={label: label for label in ("AU", "E", "O", "S", "U3-10", "U>10")},
    initial_hypotheses=(
        "Use an ulcer-first rule: a mucosal break, depression, white base, erosion, or crater supports AU, U3-10, or U>10.",
        "Choose AU for a small aphthoid focal lesion with minimal epithelial loss, often with a white base and red halo.",
        "Choose U3-10 for an ulcer larger than aphthoid but still focal and limited.",
        "Choose U>10 for a broad or extensive ulcerated region.",
        "Choose E when redness dominates and the surface is intact without an ulcer base.",
        "Choose O when swelling or enlarged villi dominate and the surface is continuous.",
        "Choose S only when luminal narrowing is the dominant finding.",
    ),
)


ULCERATION_TASK = TaskSpec(
    name="ulceration",
    description="Binary ulceration diagnosis from WCE frames.",
    labels=("NU", "U"),
    positive_label="U",
    label_descriptions={
        "NU": "No visible ulceration; includes normal mucosa, erythema, edema, or stenosis without a mucosal break.",
        "U": "Visible ulceration, including aphthoid, 3-10 mm, or greater-than-10 mm ulceration.",
    },
    controlled_findings=CONTROLLED_FINDINGS,
    source_label_map={
        "N": "NU",
        "P": "U",
        "AU": "U",
        "E": "NU",
        "O": "NU",
        "S": "NU",
        "U3-10": "U",
        "U>10": "U",
    },
    initial_hypotheses=(
        "Choose U when a mucosal break, erosion, crater, depressed lesion, or white ulcer base is visible.",
        "Choose NU when the surface is intact and findings are limited to normal mucosa, redness, swelling, or narrowing.",
        "Do not infer ulceration from redness, debris, bubbles, or poor illumination alone.",
    ),
)


GROUPED_TASK = TaskSpec(
    name="grouped3",
    description="Exploratory three-group classification of pathological WCE frames.",
    labels=("ULCERATIVE", "INFLAMMATORY", "STENOTIC"),
    label_descriptions={
        "ULCERATIVE": "Aphthoid or larger ulceration with a visible mucosal break.",
        "INFLAMMATORY": "Erythema or edema with no definite ulcer crater.",
        "STENOTIC": "Dominant luminal narrowing or stenotic opening.",
    },
    controlled_findings=CONTROLLED_FINDINGS,
    source_label_map={
        "AU": "ULCERATIVE",
        "U3-10": "ULCERATIVE",
        "U>10": "ULCERATIVE",
        "E": "INFLAMMATORY",
        "O": "INFLAMMATORY",
        "S": "STENOTIC",
    },
    initial_hypotheses=(
        "Choose ULCERATIVE for a visible mucosal break, ulcer base, erosion, crater, or depressed lesion.",
        "Choose INFLAMMATORY for dominant erythema or edema with an intact surface.",
        "Choose STENOTIC only when luminal narrowing is the dominant finding.",
    ),
)


TASK_ALIASES = {
    "binary": BINARY_TASK,
    "pathology": BINARY_TASK,
    "prompt-a": BINARY_TASK,
    "lesion6": LESION_TASK,
    "patho": LESION_TASK,
    "prompt-b": LESION_TASK,
    "ulceration": ULCERATION_TASK,
    "ulcer": ULCERATION_TASK,
    "grouped3": GROUPED_TASK,
    "grouped": GROUPED_TASK,
}


def get_task(name: str) -> TaskSpec:
    try:
        return TASK_ALIASES[name.lower()]
    except KeyError as exc:
        choices = ", ".join(sorted(TASK_ALIASES))
        raise ValueError(f"Unknown task {name!r}. Choose one of: {choices}") from exc
