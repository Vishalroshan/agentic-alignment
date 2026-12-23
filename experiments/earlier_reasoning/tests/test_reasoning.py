from alignment_reasoning.compat import validate
from alignment_reasoning.evidence import claims_of, derive_records, interval_index


def rec(times, temporal):
    frames = [{"label": f"F{k}", "surgery_time_s": t, "usable": True} for k, t in enumerate(times, 1)]
    fo = [{"label": f["label"], "surgery_time_s": f["surgery_time_s"], "change_from_previous": "x" if k else "first frame"}
          for k, f in enumerate(frames)]
    return {"clip": "clip_001", "frames": frames, "frame_observations": fo,
            "temporal_observations": [{"labels": [f["label"] for f in frames],
                                       "surgery_interval_s": [times[0], times[-1]], **temporal}]}


def test_claim_spans_and_weakness():
    r = rec([1.0, 2.0, 3.0], {"observed_changes": [{"description": "a", "frames": ["F3"]},
                                                    {"description": "b", "frames": ["F1", "F2"]}],
                               "activity": {"actions": [{"action": "contact", "certainty": "clear", "frames": ["F1"]}]}})
    c = {x["text"]: x for x in claims_of(r)}
    assert c["a"]["weak"] and c["a"]["frames"] == ["F2", "F3"] and c["a"]["start_s"] == 2.0   # needs F2 as context
    assert not c["b"]["weak"] and (c["b"]["start_s"], c["b"]["end_s"]) == (1.0, 2.0)
    assert not c["contact (clear)"]["weak"] and c["contact (clear)"]["end_s"] == 1.0
    cfp = [x for x in claims_of(r) if x["kind"] == "change_from_previous"]
    assert [(x["start_s"], x["end_s"]) for x in cfp] == [(1.0, 2.0), (2.0, 3.0)]


def test_interval_index_half_open():
    b = [0.0, 10.0, 20.0]
    assert interval_index(b, 0.0) == 0 and interval_index(b, 9.99) == 0 and interval_index(b, 10.0) == 1
    assert interval_index(b, 20.0) == 1


def test_derive_only_missing_tissue_observable():
    ok = {"clip": "a", "status": "ok", "frame_observations": []}
    fix = {"clip": "b", "status": "invalid", "batches": [{"errors": ["F2: missing ['tissue_observable']"]}],
           "frame_observations": [{"label": "F1", "tissue_observable": "yes"}, {"label": "F2"}]}
    bad = {"clip": "c", "status": "invalid", "batches": [{"errors": ["response is not valid JSON"]}],
           "frame_observations": []}
    usable, derived, unresolved = derive_records([ok, fix, bad])
    assert [r["clip"] for r in usable] == ["a", "b"] and [u["clip"] for u in unresolved] == ["c"]
    assert usable[1]["frame_observations"][1]["tissue_observable"] == "unknown" and "tissue_observable" not in fix["frame_observations"][1]
    assert derived[0]["frames_set_unknown"] == ["F2"]


def test_validate_scores():
    obj = {"results": [{"id": "V01", "scores": [0, 4, 2], "evidence": "strong", "why": "x"},
                       {"id": "V02", "scores": [5, 1, 1], "evidence": "none"},
                       {"id": "V09", "scores": [1, 1, 1], "evidence": "none"}]}
    good, errors = validate(obj, ["V01", "V02", "V03"], 3)
    assert list(good) == ["V01"]
    assert any("V02: scores" in e for e in errors) and any("V09" in e for e in errors) and "V03: no result" in errors
