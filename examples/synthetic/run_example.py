"""Run semantic refinement and procedural alignment on the synthetic case with a scripted stand-in for Qwen.

    python examples/synthetic/run_example.py work/synthetic

The real pipeline code runs unchanged; only the model is replaced, through the `generate=` hook both stages accept.
The scripted model reads the region names the synthetic descriptions contain (it understands nothing else):
  signature: dominant region of the group's observations; comparison: 'continuation' if both groups show the same
  region, else 'distinct'; compatibility: 'compatible' with the step whose target is that region, else
  'incompatible'; note-guided merge / split reviews: 'insufficient' / 'retain'.
CPU only; no model weights are loaded.
"""
import collections
import json
import re
import sys

from procedural_alignment.run import run as align_run
from semantic_refinement.run import run as refine_run

CASE = "synthetic_case"


def reply(obj):
    return {"raw_response": json.dumps(obj), "generate_s": 0.0, "input_tokens": 0, "output_tokens": 0,
            "hit_max_tokens": False}


def generate(prompt):
    if "OPERATIVE-NOTE STEPS" in prompt:                  # compatibility (procedural_alignment compat_v1)
        region = re.search(r'"dominant_activity": "region (\w+)"', prompt).group(1)
        steps = re.findall(r"Step (\d+): .*\n  target: region (\w+)", prompt)
        return reply({"assessments": [
            {"step": int(s), "compatibility": "compatible", "support": [f"observations show region {r}"]} if r == region
            else {"step": int(s), "compatibility": "incompatible", "contradict": [f"observations show region {region}"]}
            for s, r in steps]})
    if "DOCUMENTED STEP (context only)" in prompt:        # note-guided merge review
        return reply({"relation": "insufficient", "evidence": "limited", "basis": []})
    if "SEGMENT OBSERVATIONS" in prompt:                  # note-guided split review
        return reply({"decision": "retain", "evidence": "moderate", "basis": []})
    if "SEGMENT A SIGNATURE" in prompt:                   # adjacent-group comparison (semantic_refinement compare_v1)
        a, b = re.findall(r'"dominant_activity": "region (\w+)"', prompt)[:2]
        return reply({"relation": "continuation" if a == b else "distinct", "basis": ["target"], "evidence": "strong",
                      "reason": f"region {a} vs region {b}", "alternative": "none"})
    regions = collections.Counter(re.findall(r"synthetic tissue of region (\w+)", prompt))   # group signature
    return reply({"signature": {"dominant_activity": f"region {regions.most_common(1)[0][0]}"},
                  "consistency": {"decision": "retain", "evidence": "moderate", "same_structure_focus": "yes",
                                  "locations_consistent": "yes", "evolution_consistent": "yes",
                                  "multiple_interventions": "no", "reason": "one region"}})


def main(root):
    out = f"{root}/outputs"
    res = refine_run(CASE, out, "v1", ["dp:vjepa+dino"], generate)[0]
    print(f"semantic refinement: {res['original']['n_groups']} numerical groups -> {res['refined']['n_groups']} groups")
    configs = align_run(CASE, out, "v1", generate, "v1", ("original",))
    for c in configs:
        print(c["id"], [(g["key"], g["step"]) for g in c["final"]["segmentation"]["groups"]])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "work/synthetic")
