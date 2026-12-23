import json
import os
from pathlib import Path

import pytest

from note_densification.validate import STEP_FIELDS, check_claims, check_pair, sentences, source_sentences

NOTE = "The uncinate was cut in two.  The upper part was pushed outward. Next the bulla was opened."
SENTS = sentences(NOTE)


def test_sentences_and_sources():
    assert [i for i, _ in SENTS] == ["S1", "S2", "S3"]
    assert source_sentences(["the upper  part was pushed outward"], SENTS) == [["S2"]]


def claim(text, basis="documented", sources=("S1",)):
    return {"text": text, "basis": basis, "sources": list(sources)}


def test_claim_rules():
    obj = {f: [] for f in STEP_FIELDS}
    obj["surgical_objective"] = [claim("Uncinate bisected"), claim("Bulla opened", sources=["S9"]),
                                 claim("x", basis="guess"), claim("Removes tissue", sources=[])]
    obj["visual_indicators"] = [claim("Bone at the upper left of the image on the right side", "inferred_visual", [])]
    del obj["expected_final_state"]
    errors, warnings = check_claims(obj, STEP_FIELDS, SENTS, note_has_side=False, own={"S1"})
    assert "expected_final_state: missing or not a list" in errors and "expected_progression: empty" in errors
    assert any("unknown sentence IDs ['S9']" in e for e in errors)
    assert any("basis 'guess'" in e for e in errors)
    assert any("[3]: documented claim cites no note sentence" in e for e in errors)
    assert any("side (left/right)" in w for w in warnings) and any("image-relative" in w for w in warnings)
    assert any("4 claims" in w for w in warnings)


def test_pair_enums():
    errors, _ = check_pair({"structures": "similar", "visual_difficulty": "high"}, SENTS, False)
    assert any(e.startswith("structures:") for e in errors) and not any(e.startswith("visual_difficulty") for e in errors)


@pytest.mark.skipif(not Path("outputs/case_a/note_steps/v1/steps_reviewed.json").exists(), reason="needs case_a note")
def test_end_to_end_scripted_model(tmp_path):
    from note_densification.densify import run
    d = tmp_path / "case_a"
    d.mkdir()
    os.symlink(Path("outputs/case_a/note_steps").resolve(), d / "note_steps")
    before = Path("outputs/case_a/note_steps/v1/steps_reviewed.json").read_bytes()
    calls = []

    def generate(prompt):
        calls.append(prompt)
        if "STEP TO EXPAND" not in prompt and "previous answer" not in prompt:   # every relate answer fails once
            return {"raw_response": '{"structures": "same", ', "generate_s": 0, "input_tokens": 1, "output_tokens": 1,
                    "hit_max_tokens": False}
        c = [claim("Middle turbinate disarticulated", sources=["S8"])]
        obj = ({f: c for f in STEP_FIELDS} if "STEP TO EXPAND" in prompt else
               {"structures": "different", "visual_difficulty": "moderate",
                **{f: c for f in ("structures_explanation", "spatial_relationship", "change_linkage",
                                  "distinguishing_evidence", "difficulty_reason")}})
        return {"raw_response": json.dumps(obj), "generate_s": 0, "input_tokens": 1, "output_tokens": 1,
                "hit_max_tokens": False}

    dense, pairs, val = run("case_a", str(tmp_path), "t", generate)
    n = len(json.loads(before)["steps"])
    assert len(dense) == n and len(pairs) == n - 1 and len(calls) == n + 2 * (n - 1)
    assert val["sequence_unchanged"] and val["n_errors"] == 0
    assert all(p["first_attempt"]["errors"] for p in pairs) and not any(d["first_attempt"] for d in dense)
    assert all(d["documented"]["source_sentences"] for d in dense)
    assert Path("outputs/case_a/note_steps/v1/steps_reviewed.json").read_bytes() == before
    run("case_a", str(tmp_path), "t", generate)          # cached: no new generation
    assert len(calls) == n + 2 * (n - 1)
