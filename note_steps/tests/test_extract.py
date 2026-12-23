import pytest

from note_steps.extract import (PLACEHOLDER, PROMPT_FILE, STEP_KEYS, build_prompt, duplicates, locate,
                                     validate)

NOTE = "The uncinate process was\nresected with a backbiter.  The maxillary ostium was enlarged.\n"


def step(i, src):
    return {**{k: [] for k in STEP_KEYS}, "step_id": i, "step_name": "x", "anatomical_target": "x", "description": "x",
            "expected_anatomical_change": None, "video_observability": "likely", "source_text": src}


def test_prompt_has_one_placeholder():
    template = PROMPT_FILE.read_text()
    assert template.count(PLACEHOLDER) == 1 and template.rstrip().endswith(PLACEHOLDER)
    assert build_prompt(template, NOTE).rstrip().endswith("ostium was enlarged.")
    with pytest.raises(ValueError):
        build_prompt("no placeholder", NOTE)


def test_locate_after_whitespace_normalization():
    assert locate("uncinate process was resected", NOTE) == "exact"
    assert locate("The Maxillary Ostium was enlarged.", NOTE) == "ignoring_case"
    assert locate("The uncinate process ... was enlarged.", NOTE) == "fragments"
    assert locate("the middle turbinate was resected", NOTE) == "missing"


def test_validate_steps():
    ok = {"steps": [step(1, ["uncinate process was resected"]), step(2, ["maxillary ostium was enlarged"])],
          "excluded_preparation": [], "global_uncertainties": []}
    assert validate(ok, NOTE)[:2] == ([], [])
    bad = {"steps": [step(1, []), step(3, ["the sphenoid was opened"])], "excluded_preparation": []}
    errors, _, passages = validate(bad, NOTE)
    assert any("global_uncertainties" in e for e in errors) and any("not consecutive" in e for e in errors)
    assert any("step 1: no source_text" in e for e in errors) and any("not in the note" in e for e in errors)
    assert passages == [{"step_id": 3, "passage": "the sphenoid was opened", "found": "missing"}]
    assert validate(None, NOTE)[0] == ["response is not valid JSON"]


def test_duplicates_flag_later_copies():
    d = duplicates({"A": "Note one text here.", "B": "note ONE  text here.", "C": "Something entirely different."})
    assert not d["A"]["duplicate"] and d["B"] == {"case": "A", "similarity": 1.0, "duplicate": True}
    assert not d["C"]["duplicate"]
