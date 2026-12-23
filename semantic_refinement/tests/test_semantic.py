import json
import os
from pathlib import Path

import pytest

from semantic_refinement.refine import apply, check_compare, check_signature, merge_proposal, split_proposal

POS = {f"k{i}": i for i in range(8)}


def sig(decision="retain", split=(), basis=("target",), evidence="moderate"):
    return {"signature": {}, "consistency": {"decision": decision, "split_before": list(split), "split_basis": list(basis),
                                             "evidence": evidence, "same_structure_focus": "yes",
                                             "locations_consistent": "yes", "evolution_consistent": "yes",
                                             "multiple_interventions": "no"}}


def test_signature_split_positions_validated():
    r, errs = check_signature(sig("split", ["c1", "c3", "c9", "x"]), 4)
    assert r["consistency"]["split_offsets"] == [2]          # c1 cannot start a new group; c9 / x do not exist
    assert len(errs) == 3
    assert check_signature({"signature": {}}, 3)[0] is None


def test_actionability_rules():
    assert split_proposal(check_signature(sig("split", ["c2"]), 3)[0]) == ([1], None)
    assert split_proposal(check_signature(sig("split", ["c2"], evidence="limited"), 3)[0])[0] == []
    # instrument exchange or viewpoint alone never splits or merges
    assert split_proposal(check_signature(sig("split", ["c2"], basis=["instrument exchange"]), 3)[0])[0] == []
    ok = lambda **k: merge_proposal(check_compare({"relation": "continuation", "evidence": "strong", **k})[0])[0]
    assert ok(basis=["activity type"]) and not ok(basis=["numerical", "camera or viewpoint"])
    assert not merge_proposal(check_compare({"relation": "distinct", "evidence": "strong", "basis": ["target"]})[0])[0]


def test_apply_merges_splits_and_locks():
    groups = [["k0", "k1"], ["k2", "k3", "k4"], ["k5"], ["k6", "k7"]]
    locked = set()
    # split group 1 before k4; merges 0+1 (blocked: neighbour split) and 2+3 (applied)
    new, applied, blocked = apply(groups, {1: [2]}, [0, 2], POS, locked)
    assert new == [["k0", "k1"], ["k2", "k3"], ["k4"], ["k5", "k6", "k7"]]
    assert {(k, e) for k, e, _ in applied} == {("split", 3), ("merge", 5)}
    assert [(k, e) for k, e, _ in blocked] == [("merge", 1)]
    assert [c for g in new for c in g] == [c for g in groups for c in g]
    # the merged edge 5 cannot be split again, the split edge 3 cannot be merged back
    new2, applied2, blocked2 = apply(new, {3: [1]}, [1], POS, locked)
    assert new2 == new and not applied2 and {e for _, e, _ in blocked2} == {3, 5}


@pytest.mark.skipif(not Path("outputs/case_a/numerical_grouping/v1/groupings.json").exists(), reason="needs case_a inputs")
def test_end_to_end_with_scripted_model(tmp_path):
    """Scripted model: every group retained, every pair 'continuation' only at the first junction."""
    from semantic_refinement.run import run
    case = tmp_path / "case_a"
    case.mkdir()
    for d in ("numerical_grouping", "qwen_descriptions"):
        os.symlink(Path("outputs/case_a", d).resolve(), case / d)
    calls, compares = [], []

    def generate(prompt):
        calls.append(prompt)
        if "SEGMENT A SIGNATURE" in prompt:
            compares.append(prompt)
            rel = "continuation" if len(compares) == 1 else "insufficient"    # only the first junction merges
            out = {"relation": rel, "basis": ["target"], "evidence": "strong", "reason": "r", "alternative": "none"}
        else:
            out = {"signature": {"support": ["c1.F1", "zz"]}, "consistency": sig()["consistency"] | {"reason": "r"}}
        return {"raw_response": json.dumps(out), "generate_s": 0, "input_tokens": 1, "output_tokens": 1,
                "hit_max_tokens": False}

    res = run("case_a", str(tmp_path), "t", ["cpd:vjepa"], generate)
    r = res[0]
    assert r["original"]["n_groups"] == 11
    assert [(v["kind"], v["edge"]) for v in r["revisions"]] == [("merge", r["original"]["boundaries"][0]["edge"])]
    assert r["refined"]["n_groups"] == 10 and r["converged"] and r["removed_boundaries"] == [0]
    man = json.load(open(case / "semantic_refinement" / "t" / "manifest.json"))
    assert man["stats"]["invalid_signatures"] == 0
    sigs = json.load(open(case / "semantic_refinement" / "t" / "signatures.json"))["signatures"]
    assert sigs[0]["support"][0]["frame_id"].startswith("case_a_clip_001") and sigs[0]["unknown_support"] == ["zz"]
    n = len(calls)
    run("case_a", str(tmp_path), "t", ["cpd:vjepa"], generate)       # everything cached: no new generation
    assert len(calls) == n
