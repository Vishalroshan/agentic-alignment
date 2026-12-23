import json

import numpy as np

from qwen_descriptions.inputs import load_prompt
from qwen_descriptions.observe import (FALLBACK_N, PROMPT_FILE, TOP_KEYS, assemble, batches, plan_frames,
                                         validate)


def test_prompt_sections():
    p = load_prompt(PROMPT_FILE)
    assert set(p) == {"PREAMBLE", "BATCH", "PROMPT"}
    assert all(f'"{k}"' in p["PROMPT"] for k in TOP_KEYS)
    p["PREAMBLE"].format(n=3, duration=2.0), p["BATCH"].format(first="F1", last="F6", total=11)


def test_plan_frames():
    ok = np.ones(300, bool)
    ok[:5] = False                                              # dark first frames
    plan, first, last = plan_frames([60, 150], ok, fps=30)
    assert first == 5 and last == 299
    assert plan == [(5, "supplementary_start"), (60, "run_c_anchor"), (150, "run_c_anchor"), (299, "supplementary_end")]
    plan, _, _ = plan_frames([20, 280], ok, fps=30)             # anchors within 1 s of both ends
    assert [s for _, s in plan] == ["run_c_anchor", "run_c_anchor"]
    plan, _, _ = plan_frames([], ok, fps=30)
    assert len(plan) == FALLBACK_N and plan[0] == (5, "fallback") and plan[-1] == (299, "fallback")


def test_batches_overlap():
    assert batches(12) == [list(range(12))]
    for n in (13, 14, 30):
        b = batches(n)
        assert b[0][0] == 0 and b[-1][-1] == n - 1 and all(len(x) <= 12 for x in b)
        assert all(b[i][-1] == b[i + 1][0] for i in range(len(b) - 1))


def response(frames=("F1", "F2"), cite="F2"):
    return {"frames": [{"frame": f, "tissue": "x", "cavities_openings": "none visible", "instrument": None,
                        "blood": "minor", "visibility": "clear", "tissue_observable": "yes",
                        "change_from_previous": "first frame" if i == 0 else "no visible change"}
                       for i, f in enumerate(frames)],
            "temporal": {"observed_changes": [{"description": "dark opening appears", "frames": ["F1", cite]}],
                         "possible_explanations": [{"type": "camera_movement", "explanation": "view shifts",
                                                    "frames": ["F1", "F2"]}],
                         "persistent_structures": [], "camera_movement": "possible",
                         "activity": {"interaction_region": "none apparent", "actions": [], "progression": "stationary",
                                      "same_structure_focus": "unclear"},
                         "uncertainties": []}}


def test_validate():
    supplied = ["F1", "F2"]
    assert validate(response(), supplied) == ([], [])
    errors, _ = validate(response(frames=("F1",), cite="F9"), supplied)
    assert any("no observation for ['F2']" in e for e in errors) and any("'F9'" in e for e in errors)
    bad = response()
    bad["frames"][1]["blood"] = "a lot"
    del bad["temporal"]["activity"]["progression"]
    errors, warnings = validate(bad, supplied)
    assert any("temporal.activity: missing ['progression']" in e for e in errors)
    assert any("frames.blood" in w for w in warnings)
    bad = response()
    bad["temporal"]["observed_changes"][0]["frames"] = []
    assert any("claim without cited frames" in w for w in validate(bad, supplied)[1])
    assert validate(None, supplied)[0] == ["response is not valid JSON"]


def test_assemble_split_event():
    """Two requests sharing F2: one observation per frame (first request wins), evidence resolved per request."""
    rec = {"frames": [{"label": f"F{k}", "frame_id": f"A_f{k:04d}", "source": "run_c_anchor", "clip_time_s": 0.5 * k,
                       "surgery_time_s": 10 + 0.5 * k} for k in (1, 2, 3)],
           "batches": [{"labels": ["F1", "F2"]}, {"labels": ["F2", "F3"]}]}
    second = response(frames=("F2", "F3"), cite="F3")
    for k in ("observed_changes", "possible_explanations"):
        second["temporal"][k][0]["frames"] = ["F2", "F3"]
    second["frames"][0]["tissue"] = "from request 2"
    assemble(rec, [response(), second])
    assert [o["frame_id"] for o in rec["frame_observations"]] == ["A_f0001", "A_f0002", "A_f0003"]
    assert rec["frame_observations"][1]["tissue"] == "x" and rec["frame_observations"][1]["batch"] == 0
    t1, t2 = rec["temporal_observations"]
    assert t1["interval_s"] == [0.5, 1.0] and t2["surgery_interval_s"] == [11.0, 11.5]
    ev = t2["supporting_evidence"][0]
    assert ev["from"] == "observed_changes" and ev["frame_ids"] == ["A_f0002", "A_f0003"] and ev["interval_s"] == [1.0, 1.5]
