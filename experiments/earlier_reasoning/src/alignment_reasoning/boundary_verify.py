"""Semantic boundary verification: Qwen3.5-9B (text only) judges, from cached visual observations in a
+/-16 s window around each retained V-JEPA candidate, whether the intervention continues or changes.

    aa-boundary-verify --cases case_a case_b   # vlm_qwen35 -> outputs/<case>/reasoning/boundary_v1/{scores.json, requests.jsonl}

Window content (times relative to the candidate): frame observations in time order; observed claims
(changes, persistent structures, instrument actions, event-level interaction region / progression /
camera movement) and inferred explanations kept in separate sections; uncertainties; frame usability.
A claim is included only if its whole supporting span lies inside the window; claims spanning the
candidate time are marked. Not shown: V-JEPA, DINO, note steps, annotations, absolute times. Candidates
are shuffled (seed 0), given opaque IDs and scored BATCH per request; every request is cached. A
candidate with no usable frame in its window gets the neutral score 2 programmatically.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from .compat import Scorer, model_settings_text
from .evidence import FRAME_FIELDS, claims_of, derive_records, read_candidates

PROMPT_VERSION = "boundary_v1"
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / f"{PROMPT_VERSION}.md"
HALF_WINDOW_S = 16.0
BATCH = 3
MAX_CHARS = 36000     # rendered windows per request; a larger single window is sent alone
SEED = 0
NEUTRAL = 2
SUFFICIENCY = ("none", "limited", "moderate", "strong")
OBSERVED = ("observed_changes", "persistent_structures", "action", "event_summary")


def windows(case, outputs="outputs"):
    o = Path(outputs) / case
    cands, _ = read_candidates(case, outputs)
    recs = [json.loads(l) for l in open(o / "qwen_descriptions" / "v1" / "observations.jsonl")]
    usable, derived, unresolved = derive_records(recs)
    frames, claims = [], []
    for r in usable:
        meta = {f["label"]: f for f in r["frames"]}
        frames += [{"clip": r["clip"], **{k: f.get(k) for k in ("label", "surgery_time_s", *FRAME_FIELDS)},
                    "usable": meta[f["label"]]["usable"]} for f in r["frame_observations"]]
        claims += claims_of(r)
    out = []
    for c in cands:
        t, lo, hi = c["time_s"], c["time_s"] - HALF_WINDOW_S, c["time_s"] + HALF_WINDOW_S
        fr = sorted((f for f in frames if lo <= f["surgery_time_s"] <= hi), key=lambda f: f["surgery_time_s"])
        cl = [{**x, "spans_candidate": x["start_s"] < t < x["end_s"]} for x in claims
              if lo <= x["start_s"] and x["end_s"] <= hi and x["kind"] != "change_from_previous"]
        good = lambda f: f["usable"] and f.get("tissue_observable") != "no"
        nb, na = sum(good(f) for f in fr if f["surgery_time_s"] < t), sum(good(f) for f in fr if f["surgery_time_s"] >= t)
        out.append({"time_s": t, "frames": fr, "claims": cl, "usable_before": nb, "usable_after": na,
                    "flags": (["no usable frame in window"] if not nb + na else [])
                    + (["usable frames on one side only"] if (nb == 0) != (na == 0) else [])})
    return out, derived, unresolved


def render(w, oid):
    t = w["time_s"]
    lab = {(f["clip"], f["label"]): f"w{k}" for k, f in enumerate(w["frames"], 1)}
    lines = [f"Candidate {oid}", "  OBSERVED frames:"]
    for f in w["frames"]:
        ins = f.get("instrument")
        ins = "none visible" if not ins else (f"entry {ins.get('entry')}; interaction {ins.get('interaction_region')}"
                                             if isinstance(ins, dict) else str(ins))
        flag = "" if f["usable"] else " [frame flagged dark/blurred]"
        lines.append(f"    {lab[(f['clip'], f['label'])]} {f['surgery_time_s'] - t:+.1f}s{flag}: tissue: {f.get('tissue')}; "
                     f"openings: {f.get('cavities_openings')}; instrument: {ins}; blood: {f.get('blood')}; visibility: "
                     f"{f.get('visibility')}; tissue observable: {f.get('tissue_observable')}; change from previous: "
                     f"{f.get('change_from_previous')}")
    fmt = lambda x: (f"    ({','.join(lab.get((x['clip'], l), '?') for l in x['frames'])}; {x['start_s'] - t:+.1f} to "
                     f"{x['end_s'] - t:+.1f}s){' [spans candidate]' if x['spans_candidate'] else ''}"
                     f"{' (weak)' if x['weak'] else ''} {x['kind']}: {x['text']}")
    obs = sorted((x for x in w["claims"] if x["kind"] in OBSERVED), key=lambda x: (x["start_s"], x["end_s"]))
    inf = sorted((x for x in w["claims"] if x["kind"] == "possible_explanations"), key=lambda x: x["start_s"])
    unc = sorted((x for x in w["claims"] if x["kind"] == "uncertainty"), key=lambda x: x["start_s"])
    lines += ["  OBSERVED temporal claims:"] + [fmt(x) for x in obs]
    lines += ["  INFERRED explanations:"] + [fmt(x) for x in inf]
    lines += ["  Uncertainties:"] + [fmt(x) for x in unc]
    return "\n".join(lines)


def check(obj, ids):
    if not isinstance(obj, dict) or not isinstance(obj.get("results"), list):
        return {}, ["response has no 'results' list"]
    good, errors, seen = {}, [], set()
    for r in obj["results"]:
        rid = r.get("id") if isinstance(r, dict) else None
        if rid not in ids or rid in seen:
            errors.append(f"unknown or duplicate id {rid!r}")
            good.pop(rid, None)
            continue
        seen.add(rid)
        if not (isinstance(r.get("change"), int) and 0 <= r["change"] <= 4):
            errors.append(f"{rid}: change must be an integer 0-4, got {r.get('change')!r}")
            continue
        if r.get("evidence") not in SUFFICIENCY:
            errors.append(f"{rid}: evidence {r.get('evidence')!r} not in {list(SUFFICIENCY)} (kept)")
        good[rid] = {k: r.get(k) for k in ("change", "evidence", "support", "alternative")}
    return good, errors + [f"{i}: no result" for i in ids if i not in seen]


def safe(scorer, prompt, ids):
    """Scorer call that records a CUDA out-of-memory error instead of aborting the run."""
    import torch
    try:
        return scorer(prompt, ids, None, check)
    except torch.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        print(f"  request {ids}: CUDA out of memory ({len(prompt)} chars)", flush=True)
        return {}, [f"CUDA out of memory: {str(e)[:120]}"], None, None


def score_case(case, outputs="outputs", run="boundary_v1"):
    out = Path(outputs) / case / "reasoning" / run
    out.mkdir(parents=True, exist_ok=True)
    ws, derived, unresolved = windows(case, outputs)
    tpl = re.search(r"```text\n(.*?)\n```", PROMPT_FILE.read_text(), re.S).group(1)
    todo = [(i, w) for i, w in enumerate(ws) if w["usable_before"] + w["usable_after"]]
    random.Random(SEED).shuffle(todo)
    tagged = [(i, w, f"C{k:02d}") for k, (i, w) in enumerate(todo, 1)]
    groups, cur = [], []
    for x in tagged:                                   # greedy packing in shuffled order: <= BATCH and <= MAX_CHARS
        if cur and (len(cur) == BATCH or sum(len(render(w, o)) for _, w, o in cur + [x]) > MAX_CHARS):
            groups.append(cur)
            cur = []
        cur.append(x)
    groups += [cur] if cur else []
    scorer = Scorer(out / "requests.jsonl")
    print(f"{case}: {len(ws)} candidates, {len(todo)} scored in {len(groups)} requests", flush=True)
    res, log = {}, []
    prompt = lambda g: tpl.replace("{{WINDOWS}}", "\n\n".join(render(w, oid) for _, w, oid in g))
    for g in groups:
        ids = [oid for *_, oid in g]
        good, errors, rec, how = safe(scorer, prompt(g), ids)
        log.append({"key": rec and rec["key"], "ids": ids, "json": how, "errors": errors})
        for i, w, oid in g:
            if oid in good:
                res[i] = {**good[oid], "source": "qwen", "request": rec["key"]}
                continue
            g1, e1, r1, h1 = safe(scorer, prompt([(i, w, oid)]), [oid])
            log.append({"key": r1 and r1["key"], "ids": [oid], "json": h1, "errors": e1, "retry": True})
            res[i] = ({**g1[oid], "source": "qwen (single retry)", "request": r1["key"]} if oid in g1 else
                      {"change": NEUTRAL, "evidence": None, "source": "neutral (invalid response)", "flags": e1})
    opaque = {i: oid for i, _, oid in tagged}
    rows = []
    for i, w in enumerate(ws):
        r = res.get(i) or {"change": NEUTRAL, "evidence": "none", "source": "neutral (no usable evidence)"}
        rows.append({"time_s": w["time_s"], "opaque_id": opaque.get(i), **r, "frames": len(w["frames"]),
                     "usable_before": w["usable_before"], "usable_after": w["usable_after"],
                     "claims": len(w["claims"]), "claims_spanning_candidate": sum(c["spans_candidate"] for c in w["claims"]),
                     "window_flags": w["flags"]})
    uniq = list({l["key"]: scorer.cache[l["key"]] for l in log if l["key"]}.values())
    doc = {"case": case, "schema_version": 1, "prompt_version": PROMPT_VERSION,
           "prompt_sha256": hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest(), "half_window_s": HALF_WINDOW_S,
           "batch": BATCH, "seed": SEED, "neutral_score": NEUTRAL, "model": scorer.meta or model_settings_text(),
           "derived_records": derived, "unresolved_records": unresolved, "candidates": rows, "requests": log,
           "stats": {"requests": len(uniq), "generate_s": round(sum(r["generate_s"] for r in uniq), 1),
                     "output_tokens": sum(r["output_tokens"] for r in uniq),
                     "max_input_tokens": max((r["input_tokens"] for r in uniq), default=None),
                     "truncated": sum(r["hit_max_tokens"] for r in uniq),
                     "peak_vram_gb": max((r["peak_vram_gb"] for r in uniq), default=None),
                     "sources": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})}},
           "not_shown_to_model": ["V-JEPA scores", "DINO distances", "operative-note steps", "ground truth",
                                  "absolute surgery time or candidate order"]}
    json.dump(doc, open(out / "scores.json", "w"), indent=1)
    print(f"{case}: {json.dumps(doc['stats'])}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--outputs", default="outputs")
    a = p.parse_args()
    for case in a.cases:
        score_case(case, a.outputs)


if __name__ == "__main__":
    main()
