import json

import pytest

from alignment_evaluation.semantic_refinement import evaluate


def test_refuses_refinement_changed_after_freeze(tmp_path):
    d = tmp_path / "C" / "semantic_refinement" / "v1"
    d.mkdir(parents=True)
    (d / "refined_groupings.json").write_text("{}")
    (d / "manifest.json").write_text(json.dumps({"frozen_predictions": {"sha256": "0" * 64}}))
    with pytest.raises(SystemExit):
        evaluate("C", outputs=tmp_path)
