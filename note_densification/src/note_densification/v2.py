"""Operative-note densification V2: salvage V1 through a manual claim review, ground every documented claim in a
verbatim step-specific passage, quarantine unverified anatomy, and regenerate (Qwen) only what is left empty.

    aa-densify-notes-v2 --case case_a    # -> outputs/<case>/note_densification/v2/  (V1 is read, never written)

Layers: A documented (verbatim quote from the step's own passages), B anatomical/procedural knowledge (quarantined in
expert_verification.json, never alignment-ready), C visual hypotheses (conditional on an A quote). The claim review
(reviews/<case>_v1_review.txt) gives every V1 claim one verdict; the run stops if any V1 claim is unreviewed.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from alignment_common.provenance import git_revision
from alignment_common.timeline import write_json

from .densify import LLM, PROMPTS, RETRY_NOTE, sha256, template
from .validate import IMAGE_POS, SIDE, norm, sentences

REVIEWS = Path(__file__).resolve().parents[2] / "reviews"
STEP_FIELDS = ("target", "objective", "initial", "progression", "modification", "final", "spatial", "distinguishing")
V1_PAIR_FIELDS = ("structures_explanation", "spatial_relationship", "change_linkage", "distinguishing_evidence",
                  "difficulty_reason")
VERDICTS = ("keep", "corrected", "relabelled", "quarantined", "rejected", "removed", "new")
# anatomy and tissue words an A/C claim may use only if its own passages (or, when comparing, the neighbour's) do
ANATOMY = ("sinus maxillary ethmoid sphenoid turbinate lamina papyracea skull base fontanelle ostium os bulla uncinate "
           "lamella cell roof wall septum orbit orbital mucosa bone bony infundibulum meatus nasal stump face choana "
           "dura periorbita").split()
INSTRUMENT = re.compile(r"\b([A-Za-z]+) (forceps|punch|knife|scissors|backbiter)\b")
NOT_A_NAME = {"the", "a", "an", "and", "with", "using", "of", "its", "this", "both", "each", "only", "also", "uses"}
MAX_HYPOTHESES = 3


def stem(w):
    return w.lower().rstrip("s").rstrip("e")


def words(text):
    return {stem(w) for w in re.findall(r"[A-Za-z]+", text)}


ANATOMY_STEMS = {stem(w) for w in ANATOMY}


def read_review(path):
    rows = {}
    for line in open(path):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.rstrip("\n").split("‖")]
        if len(parts) != 7:
            raise SystemExit(f"{path}: expected 7 fields: {line[:80]}")
        cid, verdict, layer, field, quote, text, reason = parts
        if cid in rows or verdict not in VERDICTS:
            raise SystemExit(f"{path}: duplicate id or bad verdict: {cid}")
        rows[cid] = {"id": cid, "verdict": verdict, "layer": layer, "field": field,
                     "quote": [q.strip() for q in quote.split(" | ")] if quote else [], "text": text, "reason": reason}
    return rows


def flatten_v1(v1):
    """{claim id: {text, basis, sources}} for every V1 step and pair claim, plus the two pair enums."""
    out = {}
    for s in json.load(open(v1 / "densified_steps.json"))["steps"]:
        for f, claims in s["expected"].items():
            for i, c in enumerate(claims or []):
                out[f"s{s['step_id']}.{f}.{i}"] = c
    for p in json.load(open(v1 / "step_relationships.json"))["pairs"]:
        a, b = p["steps"]
        for k in ("structures", "visual_difficulty"):
            out[f"p{a}-{b}.{k}"] = {"text": p[k], "basis": "enum"}
        for f in V1_PAIR_FIELDS:
            for i, c in enumerate(p.get(f) or []):
                out[f"p{a}-{b}.{f}.{i}"] = c
    return out


def passage_spans(note_n, steps):
    """Each reviewed source passage located verbatim in the normalised note; overlaps between steps are errors."""
    spans, errors = {}, []
    for s in steps:
        for p in s["source_text"]:
            p = norm(p)
            i = note_n.find(p)
            if i < 0:
                errors.append(f"step {s['step_id']}: passage not in note: {p[:60]}")
                continue
            if note_n.find(p, i + 1) >= 0:
                errors.append(f"step {s['step_id']}: passage occurs more than once: {p[:60]}")
            spans.setdefault(s["step_id"], []).append({"text": p, "start": i, "end": i + len(p)})
    flat = sorted((x["start"], x["end"], sid) for sid, xs in spans.items() for x in xs)
    for (s0, e0, a), (s1, e1, b) in zip(flat, flat[1:]):
        if s1 < e0 and a != b:
            errors.append(f"steps {a} and {b}: passages overlap")
    return spans, errors


def check_claim(text, quotes, own, allowed, note_n):
    """Errors for one A or C claim. own: passages a quote must come from; allowed: passages its anatomy may come from."""
    errors = []
    if not quotes:
        errors.append("no quote")
    errors += [f"quote not verbatim in the step passages: {q!r}" for q in quotes if not any(q in p for p in own)]
    extra = (words(text) & ANATOMY_STEMS) - words(" ".join(allowed))
    if extra:
        errors.append(f"anatomy not in the passages: {sorted(extra)}")
    for m in INSTRUMENT.finditer(text):
        if m.group(1).lower() not in NOT_A_NAME and m.group(0).lower() not in note_n.lower():
            errors.append(f"instrument name not verbatim in the note: {m.group(0)!r}")
    if SIDE.search(text):
        errors.append("left/right: the note states no side")
    if IMAGE_POS.search(text):
        errors.append("image-relative position")
    return errors


def leak_words(text, own, neighbours):
    """Content words of a claim found only in a neighbouring step's passages (warning: possible leakage)."""
    w = {x for x in words(text) if len(x) >= 5}
    return sorted((w & words(" ".join(neighbours))) - words(" ".join(own)))


def run(case, outputs="outputs", run_name="v2", generate=None, review=None, term_flags=None):
    root = Path(outputs) / case
    src, v1, out = root / "note_steps" / "v1", root / "note_densification" / "v1", root / "note_densification" / run_name
    review = Path(review or REVIEWS / f"{case}_v1_review.txt")
    term_flags = Path(term_flags or REVIEWS / f"{case}_term_flags.json")
    v1_hash = {p.name: sha256(p.read_bytes()) for p in sorted(v1.iterdir())}
    out.mkdir(parents=True, exist_ok=True)
    note_path, steps_path = src / "note.txt", src / "steps_reviewed.json"
    note_n = norm(note_path.read_text())
    steps = json.load(open(steps_path))["steps"]
    sid = [s["step_id"] for s in steps]
    rows, flags = read_review(review), json.load(open(term_flags))
    v1_claims = flatten_v1(v1)

    missing = sorted(set(v1_claims) - set(rows))
    unknown = sorted(c for c in rows if c not in v1_claims and rows[c]["verdict"] != "new")
    if missing or unknown:
        raise SystemExit(f"claim review incomplete: missing {missing[:5]}, unknown {unknown[:5]}")
    spans, passage_errors = passage_spans(note_n, steps)
    if passage_errors:
        raise SystemExit("; ".join(passage_errors))
    ptext = {i: [x["text"] for x in spans[i]] for i in sid}
    sents = sentences(note_path.read_text())
    sent_spans, k = [], 0
    for i, t in sents:
        k = note_n.find(t, k)
        sent_spans.append((i, k, k + len(t)))
    for i in sid:
        for x in spans[i]:
            x["sentence"] = next(n for n, a, b in sent_spans if a <= x["start"] < b)
    split = {n: sorted({i for i in sid for x in spans[i] if a <= x["start"] < b}) for n, a, b in sent_spans}
    split = {n: v for n, v in split.items() if len(v) > 1}

    def text_of(r):
        return r["text"] or (v1_claims.get(r["id"], {}).get("text") or "")

    def scope(cid):
        if cid.startswith("new:"):
            cid = cid[4:]
        m = re.match(r"([sp])(\d+)(?:-(\d+))?\.", cid)
        return ("step", int(m[2])) if m[1] == "s" else ("pair", (int(m[2]), int(m[3])))

    items, excluded = {}, []

    def admit(r, kind, key):
        """Validate an A/C row; admitted claims are returned, failures recorded and excluded."""
        text = text_of(r)
        if kind == "step":
            own = ptext[key]
            nb = [p for j in (key - 1, key + 1) if j in ptext for p in ptext[j]]
            allowed = own + nb if r["field"] == "distinguishing" else own
        else:
            own = allowed = ptext[key[0]] + ptext[key[1]]
            nb = []
        errors = check_claim(text, r["quote"], own, allowed, note_n)
        warn = []
        if kind == "step" and r["field"] not in ("distinguishing",) and r["layer"] in "AC":
            lw = leak_words(text, own, nb)
            if lw:
                warn.append(f"possible leakage (words only in a neighbour's passages): {lw}")
        name = f"{r['id']} [{r['layer']} {r['field']}]"
        if errors or warn:
            items[name] = {"errors": errors, "warnings": warn}
        if errors:
            excluded.append({"id": r["id"], "text": text, "errors": errors})
            return None
        return {"text": text, "quote": r["quote"], "origin": r["id"] if r["id"].startswith("new:") else f"v1:{r['id']}",
                "verdict": r["verdict"]}

    rep = {i: {"step_id": i, "step_name": s["step_name"], "passages": spans[i],
               "term_flags": [f for f in flags if i in f["steps"]],
               "fields": {f: [] for f in STEP_FIELDS}, "visual_hypotheses": [],
               "uncertainties": [{"text": u, "origin": "steps_reviewed"} for u in s["uncertainties"]]}
           for i, s in zip(sid, steps)}
    pairs = {(a, b): {"steps": [a, b], "target_relation": None, "spatial": [], "objective_change": [],
                      "activity_change": [], "modification_change": [], "distinguishing": [], "shared": []}
             for a, b in zip(sid, sid[1:])}
    expert = {"quarantined": [], "rejected": []}
    for r in rows.values():
        kind, key = scope(r["id"])
        v1c = v1_claims.get(r["id"], {})
        where = f"step {key}" if kind == "step" else f"steps {key[0]}-{key[1]}"
        if r["verdict"] == "quarantined":
            expert["quarantined"].append({"id": r["id"], "scope": where, "claim": v1c.get("text"),
                                          "v1_basis": v1c.get("basis"), "verify": r["reason"].removeprefix("verify: ")})
            continue
        if r["verdict"] == "rejected":
            expert["rejected"].append({"id": r["id"], "scope": where, "claim": v1c.get("text"),
                                       "v1_basis": v1c.get("basis"), "reason": r["reason"]})
            continue
        if r["verdict"] == "removed":
            continue
        if r["layer"] == "U":
            rep[key]["uncertainties"].append({"text": text_of(r), "origin": f"v1:{r['id']}"})
            continue
        c = admit(r, kind, key)
        if c is None:
            continue
        if kind == "step":
            (rep[key]["visual_hypotheses"] if r["layer"] == "C" else rep[key]["fields"][r["field"]]).append(c)
        elif r["field"] == "target_relation":
            value, _, why = c["text"].partition(": ")
            pairs[key]["target_relation"] = {**c, "value": value, "text": why}
        else:
            pairs[key][r["field"]].append({**c, "layer": r["layer"]})

    # targeted regeneration: only steps left without any visual hypothesis
    llm = LLM(out / "requests.jsonl", generate)
    tpl = template("visual_v2")
    regenerated = []
    for i, s in zip(sid, steps):
        if rep[i]["visual_hypotheses"]:
            continue
        facts = "\n".join(f"- {c['text']}" for f in STEP_FIELDS for c in rep[i]["fields"][f])
        prompt = (tpl.replace("{{STEP_ID}}", str(i)).replace("{{STEP_NAME}}", s["step_name"])
                  .replace("{{PASSAGES}}", "\n".join(f"- {p}" for p in ptext[i])).replace("{{FACTS}}", facts))
        obj, how, rec = llm(prompt, "visual_v2", f"step {i}")
        retried = None
        if obj is None or rec["hit_max_tokens"]:
            retried = rec["key"]
            obj, how, rec = llm(prompt + RETRY_NOTE, "visual_v2", f"step {i} (retry)")
        got = (obj or {}).get("visual_hypotheses") or []
        kept = []
        for n, h in enumerate(got[:MAX_HYPOTHESES]):
            if not isinstance(h, dict):
                continue
            r = {"id": f"qwen_v2:s{i}.{n}", "verdict": "new", "layer": "C", "field": "visual",
                 "quote": [h.get("if", "")], "text": h.get("expect", ""), "reason": ""}
            c = admit(r, "step", i)
            if c:
                kept.append({**c, "origin": f"qwen_v2:{rec['key']}"})
        rep[i]["visual_hypotheses"] += kept
        regenerated.append({"step_id": i, "request": rec["key"], "first_attempt": retried, "json": how,
                            "returned": len(got), "admitted": len(kept)})

    # derived pair content: documented actions, objectives, modifications, instruments and angles of both steps
    by_id = dict(zip(sid, steps))
    for (a, b), p in pairs.items():
        def side(f, i):
            return "; ".join(c["text"] for c in rep[i]["fields"][f]) or "not documented"
        p["objective_change"].insert(0, {"text": f"step {a}: {side('objective', a)} -> step {b}: {side('objective', b)}",
                                         "origin": "derived"})
        p["activity_change"].insert(0, {"text": f"step {a}: {'; '.join(by_id[a]['actions'])} -> step {b}: "
                                                f"{'; '.join(by_id[b]['actions'])}", "origin": "steps_reviewed"})
        p["modification_change"].insert(0, {"text": f"step {a}: {side('modification', a)} -> step {b}: "
                                                    f"{side('modification', b)}", "origin": "derived"})
        ia, ib = (set(by_id[i]["instruments"]) for i in (a, b))
        if ia != ib:
            p["distinguishing"].append({"text": f"instruments: step {a} {sorted(ia) or 'not documented'}; step {b} "
                                                f"{sorted(ib) or 'not documented'}", "origin": "steps_reviewed"})
        ga, gb = (by_id[i]["endoscope_angle_degrees"] for i in (a, b))
        if ga != gb:
            p["distinguishing"].append({"text": f"endoscope angle (degrees): step {a} {ga or 'not restated'}; step {b} "
                                                f"{gb or 'not restated'}", "origin": "steps_reviewed"})

    # term flags must be verbatim in the steps they name
    flag_errors = [f"{f['term']!r} not verbatim in step {i}" for f in flags for i in f["steps"]
                   if not any(f["term"] in p for p in ptext[i])]
    dupes = [f"step {i} {f}: duplicate claim text" for i in sid for f in STEP_FIELDS
             for t, n in Counter(norm(c["text"]).lower() for c in rep[i]["fields"][f]).items() if n > 1]
    ready = {"case": case, "schema_version": 2, "layers": {
        "A": "documented: verbatim quote from this step's own passages",
        "C": "visual hypothesis conditional on the quoted documented evidence; an expectation, not an observation"},
        "excluded": "layer B (anatomical/procedural knowledge) is in expert_verification.json, unverified",
        "steps": [rep[i] for i in sid],
        "pairs": list(pairs.values())}
    pair_claims = [c for p in pairs.values() for k, f in p.items() if k != "steps" and isinstance(f, list) for c in f]
    n_b_ready = sum(c.get("layer") == "B" for c in pair_claims)
    verdicts = Counter(r["verdict"] for r in rows.values() if r["verdict"] != "new")
    categories = Counter(r["reason"].split(":")[0] for r in rows.values() if r["verdict"] in ("removed", "rejected"))
    v1_after = {p.name: sha256(p.read_bytes()) for p in sorted(v1.iterdir())}
    validation = {
        "case": case,
        "sequence_unchanged": [r["step_id"] for r in ready["steps"]] == sid
        and [r["step_name"] for r in ready["steps"]] == [s["step_name"] for s in steps],
        "v1_unchanged": v1_hash == v1_after,
        "review": {"v1_claims": len(v1_claims), "reviewed": len(v1_claims), "new_rows": sum(r["verdict"] == "new" for r in rows.values()),
                   "verdicts": dict(verdicts), "removed_or_rejected_by_category": dict(categories)},
        "passages": {"n": sum(len(v) for v in spans.values()), "overlaps": 0,
                     "sentences_split_between_steps": split},
        "term_flag_errors": flag_errors,
        "layer_B_in_alignment_ready": n_b_ready,
        "claims_excluded_by_checks": excluded,
        "duplicates": dupes,
        "items": items,
        "counts": {"A": sum(len(rep[i]["fields"][f]) for i in sid for f in STEP_FIELDS)
                   + sum(c.get("layer") == "A" for c in pair_claims)
                   + sum(p["target_relation"] is not None for p in pairs.values()),
                   "C": sum(len(rep[i]["visual_hypotheses"]) for i in sid)
                   + sum(c.get("layer") == "C" for c in pair_claims),
                   "B_quarantined": len(expert["quarantined"]), "rejected": len(expert["rejected"])},
        "regenerated": regenerated,
        "not_automated": ["anatomical correctness (manual review only; no approved reference available)",
                          "contradictions between claims (manual review only)"]}
    inputs = {str(p): sha256(p.read_bytes()) for p in (note_path, steps_path, review, term_flags)}
    write_json(ready, out / "alignment_ready.json")
    write_json({"case": case, "status": "unverified: needs an approved anatomical reference or expert review",
                **expert}, out / "expert_verification.json")
    write_json({"case": case, "rows": [{**r, "v1_text": v1_claims.get(r["id"], {}).get("text"),
                                        "v1_basis": v1_claims.get(r["id"], {}).get("basis")} for r in rows.values()]},
               out / "claim_review.json")
    write_json(validation, out / "validation.json")
    from .report import write_v2_report
    write_v2_report(case, rows, v1_claims, ready, expert, validation, out / "report.md")
    used = [llm.cache[k] for g in regenerated for k in (g["request"], g["first_attempt"]) if k]
    write_json({"case": case, "run": run_name, "git_revision": git_revision(Path(__file__).resolve().parent),
                "inputs": inputs, "v1_read_only": {str(v1 / k): h for k, h in v1_hash.items()},
                "prompts": {"visual_v2": sha256((PROMPTS / "visual_v2.md").read_bytes())},
                "model": llm.meta or "no new generation in this run (cache or nothing to regenerate)",
                "not_read": ["video descriptions", "embeddings", "ground truth", "images or video"],
                "stats": {"requests": len(used), "generate_s": round(sum(r.get("generate_s", 0) for r in used), 1)}},
               out / "manifest.json")
    print(json.dumps({k: validation[k] for k in ("sequence_unchanged", "v1_unchanged", "counts",
                                                 "layer_B_in_alignment_ready")}), flush=True)
    print(f"excluded by checks: {len(excluded)}; warnings: {sum(bool(v['warnings']) for v in items.values())}")
    return ready, expert, validation


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v2")
    a = p.parse_args()
    run(a.case, a.outputs, a.run)


if __name__ == "__main__":
    main()
