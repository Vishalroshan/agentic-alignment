import pytest

from qwen_descriptions.inputs import MANIFEST, build, load_manifest, load_prompt
from qwen_descriptions.report import KEYS, parse

needs_manifest = pytest.mark.skipif(not MANIFEST.exists(), reason="needs the private clip-selection manifest")


@needs_manifest
def test_prompt_and_manifest():
    p = load_prompt()
    assert set(p) == {"E1", "E2", "E3", "PROMPT"}
    assert p["PROMPT"].startswith("You are a visual observer") and all(f"- {k}" in p["PROMPT"] for k in KEYS)
    m = load_manifest()
    assert 15 <= len(m["clips"]) <= 20 and {c["case"] for c in m["clips"]} == {"case_b", "case_a"}
    assert all(len(c["anchors"]) >= 2 for c in m["clips"])
    assert len({(c["case"], c["clip"]) for c in m["clips"]}) == len(m["clips"])


@needs_manifest
def test_e3_input_uses_common_prompt():
    p, item = load_prompt(), load_manifest()["clips"][0]
    content, info = build(item, "E3", p)
    assert [k for k, _ in content] == ["text", "video", "text"] and content[-1][1] == p["PROMPT"]
    assert info["duration_s"] == item["duration_s"] and content[1][1].endswith(item["video"])


def test_json_parsing():
    assert parse('{"a": 1}') == ({"a": 1}, "strict")
    assert parse('```json\n{"a": 1}\n```') == ({"a": 1}, "fenced")
    assert parse('Here:\n{"a": {"b": 2}} done') == ({"a": {"b": 2}}, "extracted")
    assert parse("no json")[1] == "invalid" and parse('{"a": 1')[1] == "invalid"
