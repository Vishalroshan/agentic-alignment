"""Text of the documented steps for the two note variants. No model; reads only reviewed steps and V2 alignment_ready.

original: note_steps v1 steps_reviewed.json (name, target, description, actions, instruments, expected change,
          spatial details).
v2:       note_densification v2 alignment_ready.json (verbatim passages, layer-A fields, unresolved term flags,
          layer-C visual hypotheses marked EXPECTED, layer-A distinguishing evidence against neighbouring steps).
          Layer B (expert_verification.json) is never read.
"""
import json
import re
from pathlib import Path

V2_FIELDS = ("target", "objective", "initial", "progression", "modification", "final", "spatial", "distinguishing")


def resolve_ab(text, a, b):
    """'Step A'/'Step B' in a claim of the ordered pair (a, b) -> 'step a'/'step b' (the pair order is unambiguous)."""
    return re.sub(r"\bStep ([AB])\b", lambda m: f"step {a if m.group(1) == 'A' else b}", text)


def load_original(outputs, case, notes_run="v1"):
    steps = json.load(open(Path(outputs) / case / "note_steps" / notes_run / "steps_reviewed.json"))["steps"]
    out = {}
    for s in steps:
        lines = [f"Step {s['step_id']}: {s['step_name']}",
                 f"  target: {s['anatomical_target']}",
                 f"  description: {s['description']}",
                 f"  actions: {'; '.join(s['actions'])}",
                 f"  instruments (as written): {'; '.join(s['instruments']) or 'not documented'}",
                 f"  expected change: {s['expected_anatomical_change']}"]
        if s.get("spatial_details"):
            lines.append(f"  spatial: {'; '.join(s['spatial_details'])}")
        out[s["step_id"]] = {"name": s["step_name"], "text": "\n".join(lines)}
    return out


def v2_neighbour_claims(ready):
    """step -> ['vs step n: text'] from layer-A pair spatial and distinguishing claims (with quotes), Step A/B resolved.

    A resolved claim is kept only if all its quotes occur in the passages of the two steps of its pair."""
    passages = {s["step_id"]: " ".join(p["text"] for p in s["passages"]) for s in ready["steps"]}
    out, resolved = {}, []
    for p in ready["pairs"]:
        a, b = p["steps"]
        for c in p.get("spatial", []) + p.get("distinguishing", []):
            if c.get("layer") != "A" or not c.get("quote"):
                continue
            if not all(q in passages[a] + " " + passages[b] for q in c["quote"]):
                continue
            text = resolve_ab(c["text"], a, b)
            if text != c["text"]:
                resolved.append({"pair": [a, b], "origin": c["origin"], "before": c["text"], "after": text})
            for s, o in ((a, b), (b, a)):
                out.setdefault(s, []).append(f"vs step {o}: {text}")
    return out, resolved


def load_v2(outputs, case):
    path = Path(outputs) / case / "note_densification" / "v2" / "alignment_ready.json"
    ready = json.load(open(path))
    assert "B" not in ready["layers"], "alignment_ready must not contain layer B"
    neighbours, resolved = v2_neighbour_claims(ready)
    out = {}
    for s in ready["steps"]:
        lines = [f"Step {s['step_id']}: {s['step_name']}",
                 "  note passage: " + " ".join(f'"{p["text"]}"' for p in s["passages"])]
        for f in V2_FIELDS:
            if s["fields"].get(f):
                lines.append(f"  {f}: " + " | ".join(c["text"] for c in s["fields"][f]))
        if s.get("term_flags"):
            lines.append("  ambiguous terms kept verbatim (unresolved): " + "; ".join(t["term"] for t in s["term_flags"]))
        for h in s.get("visual_hypotheses", []):
            lines.append(f"  EXPECTED (hypothesis, not observed): {h['text']}")
        lines += [f"  {x}" for x in neighbours.get(s["step_id"], [])]
        out[s["step_id"]] = {"name": s["step_name"], "text": "\n".join(lines)}
    return out, resolved


def load_notes(outputs, case, notes_run="v1", variants=("original", "v2")):
    """{variant: {step_id: {name, text}}}, Step A/B resolutions, input paths (only the requested variants)."""
    o = Path(outputs) / case
    notes, resolved = {"original": load_original(outputs, case, notes_run)}, []
    paths = {"steps_reviewed": o / "note_steps" / notes_run / "steps_reviewed.json"}
    if "v2" in variants:    # densified from the v1 steps
        notes["v2"], resolved = load_v2(outputs, case)
        paths["alignment_ready"] = o / "note_densification" / "v2" / "alignment_ready.json"
    return {v: notes[v] for v in variants}, resolved, paths
