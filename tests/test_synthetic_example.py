"""The synthetic example end to end: real semantic refinement and procedural alignment code, scripted model."""
import importlib.util
import json
from pathlib import Path

EX = Path(__file__).resolve().parents[1] / "examples" / "synthetic"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_synthetic_case_recovers_planted_steps(tmp_path):
    load("make_case").main(tmp_path)
    load("run_example").main(tmp_path)
    o = tmp_path / "outputs" / "synthetic_case"
    sem = json.load(open(o / "semantic_refinement" / "v1" / "refined_groupings.json"))["starts"][0]
    assert (sem["original"]["n_groups"], sem["refined"]["n_groups"]) == (5, 3)
    seg = json.load(open(o / "procedural_alignment" / "v1" / "final_segmentation.json"))["configs"]
    for c in seg:
        assert [g["step"] for g in c["final"]["groups"]] == [1, 2, 3]
        assert [b["recording_time_s"] for b in c["final"]["boundaries"]] == [40.0, 80.0]
