from arise_wce.domain import BINARY_TASK
from arise_wce.pipeline import build_balanced_support_set, run_refinement
from arise_wce.state import load_refine_state


class FakeVLM:
    provider = "fake"
    model = "fake-vlm"

    def complete_json(self, *, system, prompt, image_path=None, examples=None, temperature=0.2, max_tokens=1200):
        if "Generate concise" in prompt:
            return {"hypotheses": ["Intact surface indicates N.", "A mucosal break indicates P."]}
        if "known label" in prompt:
            return {
                "observed_findings": ["mucosal_break"],
                "supporting_evidence": ["visible break"],
                "contradicting_evidence": [],
                "ambiguous_evidence": [],
                "summary": "A visible break supports pathology.",
            }
        if "Accumulated support-image evidence" in prompt:
            return {
                "hypotheses": [
                    "An intact surface without a mucosal break indicates N.",
                    "A mucosal break indicates P.",
                ],
                "changes": ["Made the normal rule explicit."],
            }
        if "Translate each diagnostic hypothesis" in prompt:
            return {
                "rules": [
                    {"rule_id": "H1", "when_all": ["intact_surface", "not_mucosal_break"], "then": "N"},
                    {"rule_id": "H2", "when_all": ["mucosal_break"], "then": "P"},
                ]
            }
        raise AssertionError(f"Unexpected prompt: {prompt[:80]}")


def test_pipeline_writes_consumable_state(tmp_path):
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"not-a-real-image-but-the-fake-vlm-does-not-read-it")
    output = tmp_path / "refine_state.json"

    state = run_refinement(
        vlm=FakeVLM(),
        task=BINARY_TASK,
        support_examples=[{"image_path": str(image), "label": "P", "frame": image.name}],
        output_path=output,
        patience=2,
    )

    assert output.exists()
    assert state.completed
    assert state.verification and state.verification.ok
    loaded = load_refine_state(output)
    assert loaded.refined_hypotheses == state.refined_hypotheses
    assert loaded.evidence_memory[0].frame == "sample.jpg"


def test_binary_support_selection_maps_lesion_labels_to_pathology(tmp_path):
    normal = tmp_path / "normal.jpg"
    lesion = tmp_path / "lesion.jpg"
    normal.write_bytes(b"x")
    lesion.write_bytes(b"x")
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("Frame,Label\nnormal.jpg,N\nlesion.jpg,AU\n", encoding="utf-8")

    support = build_balanced_support_set(tmp_path, csv_path, BINARY_TASK, per_class=1)
    assert {item["label"] for item in support} == {"N", "P"}
