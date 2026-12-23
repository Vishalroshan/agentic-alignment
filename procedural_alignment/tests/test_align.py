import json
import os
from pathlib import Path

import pytest

from procedural_alignment import align as AL
from procedural_alignment.notes import resolve_ab

STEPS = {1, 2, 3, 4}


def E(*rows):
    return [{s: r.get(s, 0.0) for s in STEPS} for r in rows]


def test_compat_missing_is_not_contradiction():
    a, errs = AL.check_compat({"assessments": [
        {"step": 1, "compatibility": "compatible", "support": ["tissue removed"]},
        {"step": 2, "compatibility": "incompatible", "contradict": [], "missing": ["no instrument type"]},
        {"step": 3, "compatibility": "partial", "support": []},
        {"step": 9, "compatibility": "compatible", "support": ["x"]}]}, STEPS)
    assert a[1]["score"] == 2 and a[2]["score"] == 0 and a[3]["score"] == 0 and 9 not in a
    assert len(errs) == 3
    assert AL.check_compat({"x": 1}, STEPS)[0] is None


def test_align_order_repeats_unmatched_and_revisit():
    labels, _, _ = AL.align(E({1: 2}, {1: 1}, {}, {2: 2}, {3: 2}), STEPS)
    assert labels == [1, 1, None, 2, 3]                     # repeats, unclear group unmatched
    labels, _, _ = AL.align(E({1: 2}, {3: 2}, {1: 2}), STEPS)
    assert labels == [1, 3, 1]                               # compatible evidence can revisit (prior is soft)
    labels, _, _ = AL.align(E({1: 2}, {3: 2}, {1: 1}), STEPS)
    assert labels == [1, 3, None]                            # partial evidence does not pay the backward cost
    doc = AL.alignment_doc([["a"], ["b"]], E({1: 1, 2: 1}, {}), STEPS, lambda g: g[0])
    assert doc["groups"][0]["ambiguous"] and doc["unmatched_groups"] == ["b"] and 4 in doc["unmatched_steps"]


def test_candidates_and_rules():
    rows = [{"step": 1}, {"step": 1}, {"step": None}, {"step": 2}]
    ass = [{}, {}, {2: {"score": 1.0}}, {}]
    assert AL.merge_candidates(rows, ass) == [(0, 1), (2, 2)]
    assert AL.split_candidates([["a", "b"], ["c"]], [{1: {"score": 1}, 3: {"score": 2}}, {1: {"score": 2}, 2: {"score": 2}}]) \
        == [(0, [1, 3])]
    known = {"a1.F1": {}, "b1.F2": {}}
    good = {"relation": "continuation", "evidence": "moderate", "basis": ["activity type"], "frames": ["a1.F1", "b1.F2"]}
    assert AL.merge_ok(good, known) == (True, None)
    assert not AL.merge_ok({**good, "frames": ["a1.F1"]}, known)[0]          # one side only
    assert not AL.merge_ok({**good, "basis": ["numerical"]}, known)[0]
    known = {"c1.F1": {}, "c3.F2": {}}
    sp = {"decision": "split", "evidence": "strong", "basis": ["target"], "split_before": ["c3", "c1", "c9"],
          "before": ["c1.F1"], "after": ["c3.F2"]}
    assert AL.split_ok(sp, 3, known) == ([2], None)
    assert AL.split_ok({**sp, "after": ["c1.F1"]}, 3, known)[0] == []           # no frame after the edge


def test_apply_split_blocks_merge_and_chains():
    pos = {f"k{i}": i for i in range(6)}
    groups = [["k0"], ["k1"], ["k2"], ["k3", "k4", "k5"]]
    new, applied, blocked = AL.apply(groups, {3: [1]}, [0, 1, 2], pos)
    assert new == [["k0", "k1", "k2"], ["k3"], ["k4", "k5"]]
    assert [b[1] for b in blocked] == [2]


def test_resolve_ab():
    assert resolve_ab("Step A uses scissors; Step B uses a punch.", 4, 5) == "step 4 uses scissors; step 5 uses a punch."


ROOT = Path(__file__).resolve().parents[2] / "outputs" / "case_a"


@pytest.mark.skipif(not (ROOT / "semantic_refinement" / "v1" / "requests.jsonl").exists(), reason="case_a inputs absent")
def test_end_to_end_scripted(tmp_path):
    from procedural_alignment.run import run
    case = tmp_path / "case_a"
    case.mkdir()
    for d in ("numerical_grouping", "qwen_descriptions", "semantic_refinement", "note_steps", "note_densification"):
        os.symlink(ROOT / d, case / d)
    calls = []

    def generate(prompt):
        calls.append(prompt)
        if "OPERATIVE-NOTE STEPS" in prompt:
            r = {"assessments": [{"step": 2, "compatibility": "partial", "support": ["tissue contact"]},
                                 {"step": 3, "compatibility": "partial", "support": ["dark opening"]}]}
        elif "DOCUMENTED STEP (context only)" in prompt:
            r = {"relation": "continuation", "evidence": "moderate", "basis": ["activity type"], "frames": ["zz.F1"]}
        elif "SEGMENT OBSERVATIONS" in prompt:
            r = {"decision": "split", "evidence": "moderate", "basis": ["activity type"], "split_before": ["c2"],
                 "before": ["c1.F1"], "after": ["c2.F1"]}
        else:                                                # signature_v1 of a modified group
            r = {"signature": {"dominant_activity": "contact"}, "consistency": {"decision": "retain", "evidence": "moderate"}}
        return {"raw_response": json.dumps(r), "generate_s": 0.0, "input_tokens": 1, "output_tokens": 1}

    before = {p: p.stat().st_mtime for p in (ROOT / "semantic_refinement" / "v1").iterdir()}
    configs = run("case_a", tmp_path, "t", generate)
    out = case / "procedural_alignment" / "t"
    assert {p: p.stat().st_mtime for p in (ROOT / "semantic_refinement" / "v1").iterdir()} == before
    # merges cite no shown frame -> rejected; splits at c2 of every nominated multi-clip group are applied
    for c in configs:
        if "derived_from" in c:      # +fixed: one contiguous segment per documented step
            n_steps = len(json.load(open(ROOT / "note_steps" / "v1" / "steps_reviewed.json"))["steps"])
            assert c["initial"]["segmentation"]["n_groups"] == c["final"]["segmentation"]["n_groups"] == n_steps
            continue
        assert not any(m["accepted"] for m in c["refinement"]["merge_review"])
        assert all(s["accepted"] for s in c["refinement"]["split_review"])
        assert c["final"]["segmentation"]["n_groups"] == c["initial"]["segmentation"]["n_groups"] + len(
            c["refinement"]["split_review"])
    n_sig = sum("Task 1: write a structured signature" in p for p in calls)
    modified = {k for c in configs for k in c["refinement"]["modified_groups"]}
    assert n_sig == len(modified) - len(modified & {s["key"] for s in json.load(
        open(ROOT / "semantic_refinement" / "v1" / "signatures.json"))["signatures"]})   # only new groups are signed
    m = json.load(open(out / "manifest.json"))
    assert set(m["frozen_predictions"]) == {"compatibility.json", "alignments.json", "refinements.json",
                                            "final_segmentation.json"}
    n = len(calls)
    run("case_a", tmp_path, "t", generate)                   # rerun: everything cached
    assert len(calls) == n


def test_align_fixed_one_run_per_step_in_order():
    E = [{1: 2, 2: 0, 3: 0}, {1: 0, 2: -2, 3: 2}, {1: 0, 2: 2, 3: 0}, {1: 0, 2: 0, 3: 2}]
    labels, total = AL.align_fixed(E, {1, 2, 3})
    assert labels == [1, 1, 2, 3] and total == 6          # group 2 prefers step 3 but must precede step 2
    assert AL.align_fixed(E[:2], {1, 2, 3}) == (None, None)
