import json
import os
from pathlib import Path

import pytest

from note_densification.v2 import REVIEWS, check_claim, passage_spans

NOTE = "A curved probe was used to open the bulla lamella. The remaining bulla lamella was removed with a cutting forceps."
OWN = ["A curved probe was used to open the bulla lamella."]


def test_claim_checks():
    ok = check_claim("The curved probe opens the bulla lamella.", ["open the bulla lamella"], OWN, OWN, NOTE)
    assert ok == []
    bad = check_claim("Microfracture forceps open the maxillary sinus on the left of the screen.",
                      ["open the bulla"], OWN, OWN, NOTE)
    assert any("anatomy not in the passages" in e and "maxillary" in e for e in bad)
    assert any("'Microfracture forceps'" in e for e in bad)
    assert any("left/right" in e for e in bad) and any("image-relative" in e for e in bad)
    assert check_claim("x", ["opened the bulla"], OWN, OWN, NOTE) == ["quote not verbatim in the step passages: "
                                                                         "'opened the bulla'"]


def test_passage_overlap_and_absence():
    steps = [{"step_id": 1, "source_text": ["open the bulla lamella"]},
             {"step_id": 2, "source_text": ["the bulla lamella. The remaining", "not in the note"]}]
    _, errors = passage_spans(NOTE, steps)
    assert any("overlap" in e for e in errors) and any("not in note" in e for e in errors)


CASE_A = Path("outputs/case_a/note_densification/v1/densified_steps.json")


@pytest.mark.skip(reason="needs private case outputs; its note passages are not part of the public repository")
def test_v2_end_to_end_scripted(tmp_path):
    from note_densification.v2 import run
    d = tmp_path / "case_a"
    (d / "note_densification").mkdir(parents=True)
    os.symlink(Path("outputs/case_a/note_steps").resolve(), d / "note_steps")
    os.symlink(Path("outputs/case_a/note_densification/v1").resolve(), d / "note_densification" / "v1")
    calls = []

    def generate(prompt):
        calls.append(prompt)
        hyp = [{"if": "<a passage of the case note>", "expect": "An opening widens toward the back of the cavity."},
               {"if": "<a passage of the case note>", "expect": "Bone of the orbit is visible."}]
        return {"raw_response": json.dumps({"visual_hypotheses": hyp}), "generate_s": 0, "input_tokens": 1,
                "output_tokens": 1, "hit_max_tokens": False}

    ready, expert, val = run("case_a", str(tmp_path), "t", generate)
    assert val["sequence_unchanged"] and val["v1_unchanged"] and val["layer_B_in_alignment_ready"] == 0
    assert len(calls) == 1 and "Step 3:" in calls[0]                       # only the step left without hypotheses
    step3 = ready["steps"][2]["visual_hypotheses"]
    assert [c["text"] for c in step3] == ["An opening widens toward the back of the cavity."]   # anatomy guard
    assert expert["quarantined"] and expert["rejected"]
    assert "microfracture" not in json.dumps(ready).lower()
    assert not any("papyracea" in c["text"] for s in ready["steps"] for f in s["fields"].values() for c in f)
    assert all(c["quote"] for s in ready["steps"] for f in s["fields"].values() for c in f)

    rows = (REVIEWS / "case_a_v1_review.txt").read_text().splitlines()
    short = tmp_path / "review.txt"
    short.write_text("\n".join(r for r in rows if not r.startswith("s4.visual_indicators.2 ")))
    with pytest.raises(SystemExit, match="missing"):
        run("case_a", str(tmp_path), "t2", generate, review=short)
