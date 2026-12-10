import json

from arise_wce.state import RefineState, load_refine_state, load_refined_hypotheses, save_refine_state


def test_state_round_trip(tmp_path):
    path = tmp_path / "refine.json"
    state = RefineState(
        task="binary",
        provider="test",
        model="fake",
        initial_hypotheses=["Initial"],
        refined_hypotheses=["Refined"],
    )
    save_refine_state(state, path)

    loaded = load_refine_state(path)
    assert loaded.refined_hypotheses == ["Refined"]
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == "1.0"


def test_legacy_history_loader(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"history": [{"new_hypotheses": ["Last rule"]}]}), encoding="utf-8")
    assert load_refined_hypotheses(path) == ["Last rule"]
