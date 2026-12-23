import json

import pytest

from alignment_evaluation.numerical_grouping import evaluate, prf


def test_prf_one_to_one():
    r = prf([10.0, 10.5, 30.0], [10.2, 50.0], 1.0)
    assert r["tp"] == 1 and r["precision"] == pytest.approx(1 / 3) and r["recall"] == 0.5


def test_refuses_predictions_changed_after_freeze(tmp_path):
    d = tmp_path / "C" / "numerical_grouping" / "v1"
    d.mkdir(parents=True)
    (d / "groupings.json").write_text("{}")
    (d / "manifest.json").write_text(json.dumps({"frozen_predictions": {"sha256": "0" * 64}}))
    with pytest.raises(SystemExit):
        evaluate("C", outputs=tmp_path)
