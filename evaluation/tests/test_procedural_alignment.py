import json

import pytest

from alignment_evaluation.procedural_alignment import evaluate, step_scores


def test_refuses_predictions_changed_after_freeze(tmp_path):
    d = tmp_path / "C" / "procedural_alignment" / "v1"
    d.mkdir(parents=True)
    (d / "alignments.json").write_text("{}")
    (d / "manifest.json").write_text(json.dumps({"frozen_predictions": {"alignments.json": "0" * 64}}))
    with pytest.raises(SystemExit):
        evaluate("C", outputs=tmp_path)


def test_step_scores_only_on_mapped_time():
    steps = [{"step": "X", "start_s": 0, "end_s": 10}, {"step": "Y", "start_s": 10, "end_s": 20}]
    groups = [{"step": 1, "recording_start_s": 0, "recording_end_s": 5},
              {"step": None, "recording_start_s": 5, "recording_end_s": 10},
              {"step": 2, "recording_start_s": 10, "recording_end_s": 20}]
    s = step_scores(groups, steps, {"X": [1]}, 20)          # Y unmapped: excluded, not counted wrong
    assert s["mapped_time_frac"] == 0.5 and s["accuracy_on_mapped"] == 0.5 and s["accuracy_on_assigned"] == 1.0
