import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT.parent / "claude_procedural_alignment_case_a_v2"
pytestmark = pytest.mark.skipif(not (WS / "evidence" / "groups.txt").exists(), reason="case workspace not present")


def call(name, **args):
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, (str, int)) else json.dumps(v)}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


SCRIPT = [
    call("list_files"),
    call("get_evidence", id="G19", page=1),
    call("get_evidence", id="G99"),
    call("record_assessment", group="G03", step=3, compatibility="partial",
         support=["contact at G03:c1.F1", "G03:c9.F9 invented"], contradict=[], missing=["scissors not named"],
         alternatives=[4], uncertainty="x"),
    call("read_lines", file="../predictions/alignments.json", start=1, count=5),
    call("record_revision", kind="merge", at="G14|G15", decision="accepted", evidence=["G14|G15:b1.F1 same contact"], reason="r"),
    "I think I am done.",
    call("get_evidence", id="G19", page=1) + call("note", text="G19 page 1 read twice"),
    call("set_alignment", config="fixed", phase="initial", assignments=[{"group": "G01", "step": None}]),
    call("get_evidence", id="G23", page=1) + call("get_evidence", id="G23", page=2) + call("get_evidence", id="G23", page=3),
    call("save_predictions", report="r", method="m"),
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    from qwen_descriptions.infer import MODELS, model_path
    return AutoTokenizer.from_pretrained(model_path(MODELS["qwen35"])[0])


def test_agent_loop_with_scripted_model(tmp_path, tok):
    from procedural_alignment.tool_agent import Agent
    it = iter(SCRIPT)
    gen = lambda text: (next(it), 0.1, 0, 50, 0.0)
    ag = Agent(WS, tmp_path / "run", "case_a", max_turns=len(SCRIPT), max_hours=1, generate=gen, tokenizer=tok, budget=10000)
    M = ag.run()
    calls = [c for r in ag.log for c in r["calls"]]
    errs = [c.get("error", "") for c in calls if c.get("ok") is False]
    assert any("unknown evidence id" in e for e in errs)
    assert any("no such workspace file" in e for e in errs)                          # confined to the workspace copy
    a = next(c for c in calls if c["name"] == "record_assessment")
    assert a["labels_valid"] == 1 and a["labels_invalid"] == ["G03:c9.F9"]
    assert "G14+G15" in ag.W.final_groups() and ag.W.modified() == ["G14+G15"]
    assert M["invalid"]["replies_without_tool_call"] == 1
    assert M["calls"]["evidence_reread_still_in_context"] + M["calls"]["evidence_reread_after_eviction"] == 1
    assert M["context"]["evicted_turns_total"] > 0                                    # whole turns were evicted
    assert M["invalid"]["results_withheld_for_context"] >= 1                          # one turn cannot overflow the budget
    assert max(M["prompt_tokens_by_turn"]) <= 10000
    assert M["stopped_by"] == "max_turns" and not (tmp_path / "run" / "predictions").exists()
    man = json.load(open(tmp_path / "run" / "predictions_partial" / "manifest.json"))
    assert man["partial"] and man["missing_or_invalid"]
    assert not (tmp_path / "run" / "workspace" / "predictions").exists()


def test_complete_state_saves_and_fixed_adds_no_boundary(tmp_path, tok):
    from procedural_alignment.tool_agent import Agent, assemble
    ag = Agent(WS, tmp_path / "run", "case_a", 1, 1, generate=None, tokenizer=tok)
    W = ag.W
    G = list(W.initial_groups())
    for g in G:
        ag.run_tool("record_assessment", {"group": g, "step": 3, "compatibility": "unclear", "support": [], "contradict": [],
                                          "missing": [], "alternatives": [], "uncertainty": ""})
    seq = [min(13, i + 1) for i in range(len(G))]                                    # 1..13 then 13 repeated
    for ph in ("initial", "final"):
        ag.run_tool("set_alignment", {"config": "flexible", "phase": ph, "assignments": [{"group": g, "step": 5} for g in G]})
        msg, _ = ag.run_tool("set_alignment", {"config": "fixed", "phase": ph,
                                               "assignments": [{"group": g, "step": s} for g, s in zip(G, seq)]})
        assert "fixed constraint: satisfied" in msg
    assert ag.problems() == []
    files, _, _ = assemble(W, "r", "m")
    fx = files["final_segmentation.json"]["configs"][1]["final"]
    assert fx["n_groups"] == 13 and len(fx["boundaries"]) == 12
    W.s["alignments"]["fixed"]["initial"][G[0]]["step"] = 2                            # 2 before 1: out of order
    assert any("note order" in p or "every step" in p for p in W.fixed_problems("initial"))
