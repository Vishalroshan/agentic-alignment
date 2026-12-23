import json
import os
import re
from pathlib import Path

import pytest

from procedural_alignment import staged_rules as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
HAS_CASE_A = (OUT / "case_a" / "qwen_descriptions" / "v1" / "observations.jsonl").exists()


def test_quotes_and_citations():
    lines = {"clip_001.F1": {"text": "tissue: Pale curved bony surface; openings: none", "grade": "frame"},
             "clip_001.L1": {"text": "Instrument tip retracts slightly", "grade": "weak"}}
    p = "clip_001.F1 clip_001.L1"
    assert R.quote_match("pale curved bony", lines["clip_001.F1"]["text"]) == "exact"
    assert R.quote_match("pale bony curved surface", lines["clip_001.F1"]["text"]) == "near"
    assert R.quote_match("dark opening", lines["clip_001.F1"]["text"]) == "none"
    c = R.check_citation(["clip_001.L1", "clip_001.F1", "clip_009.F1"], "Pale curved", lines, p)
    assert c["match"] == "exact" and c["grade"] == "frame" and c["labels_invalid"] == ["clip_009.F1"]
    assert R.check_citation(["clip_001.F1"], "pale", lines, "")["match"] == "none"    # label not printed in prompt
    w = R.check_citation(["clip_001.L1"], "pale curved bony", lines, p)                # quote from another printed line
    assert w["match"] == "wrong_label" and w["found_in"] == "clip_001.F1" and not R.cited(w)


def test_schema_soft_and_fatal():
    sch = {"type": "object", "additionalProperties": False, "required": ["w"],
           "properties": {"w": {"enum": ["1", "2"]}, "q": {"type": "string", "maxLength": 3}}}
    assert R.schema_errors({"w": "1"}, sch) == []
    assert {s for s, _ in R.schema_errors({"w": "1", "q": "long", "x": 1}, sch)} == {"soft"}
    assert {s for s, _ in R.schema_errors({"w": "3"}, sch)} == {"fatal"}


def test_shortlist_prior_siblings_and_window():
    m = {j: 0.0 for j in range(1, 14)}
    m.update({6: 1.0, 7: 1.0, 8: 1.0, 5: 0.5})
    assert R.shortlist(m, 6, 13) == [6, 7, 8]                       # tied siblings, prior included
    m2 = {j: 0.0 for j in range(1, 14)}
    m2.update({5: 1.0, 6: 1.0, 7: 1.0, 8: 1.0})
    assert R.shortlist(m2, 7, 13) == [5, 6, 7, 8]                   # sibling tie at the cut-off kept (cap 4)
    m3 = {j: 0.0 for j in range(1, 14)}
    m3.update({12: 1.0})
    assert 12 not in R.shortlist(m3, 6, 13)                         # outside the prior window
    assert 2 in R.shortlist({j: (1.0 if j in (3, 4, 5) else 0.0) for j in range(1, 14)}, 2, 13)


def test_aggregate_flip_tie_and_untested():
    res = [{"a": 1, "b": 2, "winner": "1"}, {"a": 2, "b": 1, "winner": "1"},       # flip favouring first position
           {"a": 1, "b": 3, "winner": "1"}, {"a": 3, "b": 1, "winner": "2"},       # consistent: 1 beats 3
           {"a": 2, "b": 3, "winner": "tie"}, {"a": 3, "b": 2, "winner": None}]    # tie + invalid
    w, d = R.aggregate([1, 2, 3], res)
    assert d["flips"] == 1 and d["flip_first"] == 1 and d["consistent"] == 1 and d["ties"] == 1
    assert w[1] == pytest.approx(0.75) and w[3] == pytest.approx(1 / 6)
    m = {j: 0.0 for j in range(1, 5)}
    V = R.emissions(m, w, [1, 2, 3], 4, False)
    assert V[4] == -0.5 and V[4] <= min(V[j] for j in (1, 2, 3)) and V[None] == R.NULL_ACTIVE


def test_decoders():
    K = 4
    V = [{1: 1.0, 2: 0, 3: 0, 4: 0, None: -0.6}, {1: 0, 2: 0, 3: 0, 4: 1.0, None: -0.6},
         {1: 0, 2: 0, 3: 1.0, 4: 0, None: -0.6}, {1: 0, 2: 0, 3: 0, 4: 0, None: 0.3}]
    O = [R.order_prior(f, K) for f in (0.1, 0.35, 0.6, 0.9)]
    assert R.decode(V, O, K, lam=0.0)[0] == [1, 4, 3, None]          # visual only: no order
    assert R.decode(V, O, K, lam=0.5)[0] == [1, 4, 3, None]          # a 1.0 visual margin beats the revisit cost
    Vs = [dict(v) for v in V]
    Vs[1].update({2: 0.8})                                             # small margin (0.2): order prior wins
    soft = R.decode(Vs, O, K, lam=0.5)[0]
    assert soft[1] == 2 and R.attribute(Vs[1], 2)["decided_by"] == "order_override"
    assert R.order_only([0.1, 0.35, 0.6, 0.9], K) == [1, 2, 3, 4]
    assert R.decode_fixed(V, O, K)[0] == [1, 2, 3, 4]
    assert R.decode_fixed(V[:3], O[:3], K)[0] is None
    a = R.attribute(V[1], 2)
    assert a["decided_by"] == "order_override" and a["visual_best"] == 4 and a["visual_margin"] == 1.0
    t = R.attribute({1: -0.5, 2: -0.5, 3: -0.5, None: -0.7}, 2)                       # no visual preference
    assert t["visual_best"] is None and t["decided_by"] == "order_tiebreak" and len(t["visual_ties"]) == 3
    # free start: a window may start after earlier steps without skip penalty
    Vw = [{1: 0, 2: 0, 3: 0, 4: 1.0, None: -0.6}]
    assert R.decode(Vw, [R.order_prior(0.9, K)], K, lam=0.5, free_start=True)[0] == [4]


def test_edge_rules():
    nums = lambda a, b: {"motion": {"band": a}, "appearance": {"band": b}}
    ev_ok = [{"side": "left", "match": "exact", "grade": "frame"}, {"side": "right", "match": "exact", "grade": "frame"}]
    facts = {"eligible": True, "left_has_mod": True, "right_has_mod": False, "left_absent_all": False, "right_absent_all": True}
    cont = {"verdict": "same_target_same_activity", "same_target": True, "confidence": "high"}
    assert R.propose_edge("junction", cont, ev_ok, nums("M", "L"), facts)["action"] == "merge"
    assert R.propose_edge("junction", cont, ev_ok, nums("H", "H"), facts)["rule"] == "MG2"
    assert R.propose_edge("junction", cont, ev_ok[:1], nums("M", "L"), facts)["action"] == "none"
    assert R.propose_edge("internal", cont, ev_ok, nums("M", "L"), facts)["action"] == "none"
    new = {"verdict": "completion_then_new_target", "same_target": False, "confidence": "medium"}
    assert R.propose_edge("internal", new, ev_ok, nums("L", "L"), facts)["rule"] == "SP3"
    assert R.propose_edge("internal", {**new, "verdict": "instrument_exchange_only"}, ev_ok, nums("H", "H"), facts)["action"] == "none"
    ipc = {**new, "verdict": "instrument_presence_change"}
    assert R.propose_edge("internal", ipc, ev_ok, nums("M", "M"), facts)["action"] == "split"
    assert R.propose_edge("internal", new, ev_ok, nums("H", "H"), {**facts, "eligible": False})["rule"] == "ineligible"
    assert R.v6_check({"verdict": "both_inactive_same_view"}, {"left_shown_instr": True, "right_shown_instr": False})[0] \
        == "insufficient_evidence"


def test_audit_checks():
    prof = {j: {"observability": "observable"} for j in range(1, 6)} | {1: {"observability": "not_documented"}}
    diag = {"flips": 0, "cycles": 0}
    A = [{"segment": s, "candidates": c, "diagnostics": d} for s, c, d in
         (("G1", [1, 2], diag), ("G2", [3, 4], {"flips": 1, "cycles": 0}), ("G3", [2, 3], diag), ("G4", [3, 5], diag))]
    rows = [{"step": 1, "decided_by": "visual", "visual_best": 1, "visual_ties": [1], "visual_margin": 0, "runner_up_gap": 0.5},
            {"step": 3, "decided_by": "order_tiebreak", "visual_best": None, "visual_ties": [3, 4], "visual_margin": 0,
             "runner_up_gap": 0},
            {"step": 2, "decided_by": "order_override", "visual_best": 3, "visual_ties": [3], "visual_margin": 0.3,
             "runner_up_gap": -0.3},
            {"step": 3, "decided_by": "visual", "visual_best": 3, "visual_ties": [3], "visual_margin": 0, "runner_up_gap": 0.1}]
    rows[3]["step"] = 4                                                               # never compared for G4
    got = {(f["segment"], f["type"]) for f in R.audit_checks(A, rows, prof)}
    assert got == {("G1", "unobservable_label"), ("G2", "no_visual_preference"), ("G2", "inconsistent_preferences"),
                   ("G3", "order_override"), ("G3", "backward_transition"), ("G4", "untested_label"), ("G4", "weak_margin")}
    assert [f["recheck_add"] for f in R.audit_checks(A, rows, prof) if f["recheck_add"]] == [4]


@pytest.mark.skipif(not HAS_CASE_A, reason="case_a outputs not present")
def test_profiles_mask_anatomy_on_case_a():
    steps = json.load(open(OUT / "case_a" / "note_steps" / "v2" / "steps_reviewed.json"))["steps"]
    P = R.profiles(steps)
    assert {P[1]["observability"], P[2]["observability"]} == {"not_documented"}
    assert P[11]["observability"] == "not_observable"
    assert "displacement" in P[4]["types"] and "separation" in P[3]["types"]
    for s in steps:
        for w in re.findall(r"[a-z]+", s["anatomical_target"].lower()):
            if len(w) > 4 and w not in R.KEEP:
                assert w not in P[s["step_id"]]["text"].lower(), (s["step_id"], w)


def fake_generate(prompt):
    """Schema-valid replies citing real lines of the prompt (exercises the wiring, not the model)."""
    fr = re.findall(r"(clip_\d{3}\.F\d+) \(t\+[\d.]+ s\)[^:]*: tissue: ([^;]+)", prompt)
    first = lambda i=0: fr[min(i, len(fr) - 1)]
    q = lambda t: " ".join(t.split()[:4])
    if "List what happens in ONE clip" in prompt:
        cid = re.search(r"\nCLIP:\n\[(clip_\d{3})\]", prompt).group(1)
        own = [f for f in fr if f[0].startswith(cid)]
        obj = {"clip_id": cid, "instrument_state": "present_all", "events": [
            {"type": "displacement", "labels": [own[0][0]], "quote": q(own[0][1]), "basis": "frame", "target_descriptor": "x"},
            {"type": "contact_only", "labels": [own[-1][0]], "quote": q(own[-1][1]), "basis": "frame", "target_descriptor": "x"}],
            "episode": {"status": "continues", "target_descriptor": "x", "labels": []}, "caveats": []}
    elif "sceptical reviewer" in prompt:
        n = len(re.findall(r'"event_index"', prompt.split("CLAIMED EVENTS:")[1]))
        obj = {"clip_id": "x", "verdicts": [{"event_index": i, "status": "upheld", "reason": "stated_directly",
                                             "counter_labels": []} for i in range(n)]}
    elif "CONTINUES across the cut" in prompt:
        e = int(re.search(r"cut number (\d+)", prompt).group(1))
        obj = {"edge": e, "verdict": "completion_then_new_target" if e % 2 else "same_target_same_activity",
               "left_state": "ongoing", "right_state": "same_target", "same_target": True, "confidence": "medium",
               "evidence": [{"side": "left", "label": first(0)[0], "quote": q(first(0)[1])},
                            {"side": "right", "label": fr[-1][0], "quote": q(fr[-1][1])}]}
    elif "Argue the OPPOSITE" in prompt:
        obj = {"edge": 0, "counter_argument": "none", "counter_evidence": [], "stands": True}
    elif "better supported" in prompt:
        sl = re.findall(r"  (clip_\d{3}\.[FL]\d+) [^\n]*?: ([^\n;]+)", prompt.split("Selected lines:")[1])
        sup = [{"label": sl[0][0], "quote": q(sl[0][1])}] if sl else []
        obj = {"winner": "1" if sup else "neither", "support_1": sup, "support_2": [], "missing_1": [], "missing_2": [],
               "contradiction": [], "confidence": "medium", "need_more_evidence": []}
    else:
        raise AssertionError("unexpected prompt")
    return {"raw_response": json.dumps(obj), "generate_s": 0.0, "input_tokens": len(prompt) // 4, "output_tokens": 50,
            "hit_max_tokens": False, "peak_vram_gb": 0.0}


@pytest.mark.skipif(not HAS_CASE_A, reason="case_a outputs not present")
def test_v3_pipeline_wiring(tmp_path, monkeypatch):
    from procedural_alignment.staged_reasoning import V3
    monkeypatch.chdir(ROOT)
    v = V3("case_a", "outputs", "unused", (14, 16), "v2", out_dir=tmp_path, generate=fake_generate)
    v.run()
    M = json.load(open(tmp_path / "pilot_metrics.json"))
    assert M["summary"]["json_valid_final"].split("/")[0] == M["summary"]["json_valid_final"].split("/")[1]
    assert M["summary"]["edges_screened"] == len(v.clips) - 1                  # every edge screened
    assert M["citations"]["S2_events"]["exact"] == M["citations"]["S2_events"]["n"]
    st = json.load(open(tmp_path / "state" / "S5_segmentations.json"))
    clips = [c for s in st["final"] for c in s["clips"]]
    assert clips == [c["clip_id"] for c in v.clips]                             # contiguous partition
    D = json.load(open(tmp_path / "state" / "S7_decode.json"))
    assert len(D["final"]["soft_order"]["groups"]) == len(st["final"])
    assert (tmp_path / "pilot_report.md").exists() and (tmp_path / "manifest.json").exists()
    for p in (tmp_path / "state").glob("*.json"):                               # no prompt text leaks into state
        assert "{{" not in p.read_text()


def test_context_exp_helpers():
    from procedural_alignment.experiments.context_length_test import frame_fields, step_of
    assert [step_of(x, 13) for x in (5, "5", "Step 12", "unmatched", "14", "x")] == [5, 5, 12, "unmatched", None, None]
    t = "tissue: Pale bone; reddish mucosa; openings: none visible; instrument: entry left; blood: mild"
    assert frame_fields(t) == "tissue: Pale bone; reddish mucosa; openings: none visible"   # ';' inside a field kept
