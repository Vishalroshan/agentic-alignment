import json
import pytest
from alignment_common.timeline import (build_units, units_from_lengths, source_clips, make_timeline,
                                       timeline_from_masks_run, timeline_clips, load_timeline,
                                       validate_timeline)


def masks_run(tmp_path, lens):
    (tmp_path / "anchors.jsonl").write_text(
        "".join(json.dumps({"clip": f"{s}.mp4", "n_frames": n}) + "\n" for s, n in lens))
    return tmp_path


def test_timeline_matches_masks_run(tmp_path):
    lens = [("clip_002", 300), ("clip_001", 60), ("clip_003", 900)]
    run = masks_run(tmp_path, lens)
    tl = timeline_from_masks_run(run)
    assert timeline_clips(tl) == source_clips(run)
    assert tl["n_frames"] == 1260 and tl["duration_s"] == 42.0 and tl["source_offset_frames"] == 0
    assert units_from_lengths(sorted(lens)) == build_units(run)


def test_timeline_roundtrip_and_validation(tmp_path):
    tl = make_timeline([{"name": "case_d", "n_frames": 18259, "path": "/x.mp4"}], 10)
    p = tmp_path / "timeline.json"
    p.write_text(json.dumps(tl))
    assert load_timeline(p) == tl
    assert timeline_clips(tl)[0]["end_s"] == 18259 / 30
    for bad in (dict(tl, n_frames=1), dict(tl, fps=25.0), dict(tl, sources=[]),
                dict(tl, source_offset_frames=-1), dict(tl, schema_version=2)):
        with pytest.raises(ValueError):
            validate_timeline(bad)
