"""Densify reviewed operative-note steps into expected intervention signatures (Qwen3.5-9B, text only).

    aa-densify-notes --case case_a    # vlm_qwen35 env -> outputs/<case>/note_densification/v1/

Reads only note.txt and steps_reviewed.json (outputs/<case>/note_steps/v1/), both unmodified.
Documented fields (ID, name, target, description, actions, instruments, spatial details, endoscope angles,
source passages) are copied from the reviewed steps; the model adds expected-signature claims, each tagged
documented / general_knowledge / inferred_visual with note sentence IDs (prompts/densify_v1.md), then one
relationship per neighbouring pair (prompts/relate_v1.md). Every prompt and raw response is kept in
requests.jsonl (key = SHA-256 of the prompt); a rerun generates nothing already cached.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from alignment_common.provenance import git_revision
from alignment_common.timeline import write_json

from .validate import SIDE, STEP_FIELDS, check_claims, check_pair, sentences, source_sentences

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
MAX_NEW_TOKENS = 3072
# one re-ask when a response is not JSON or is truncated (greedy decoding would otherwise repeat it)
RETRY_NOTE = ("\n\nYour previous answer to this request was not complete, valid JSON. Return the complete JSON "
              "object only, with at most 3 claims per list and no repeated claims.")
DOCUMENTED = ("description", "actions", "instruments", "spatial_details", "endoscope_angle_degrees", "source_text")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def template(name):
    return re.search(r"```text\n(.*?)\n```", (PROMPTS / f"{name}.md").read_text(), re.S).group(1)


class LLM:
    """Prompt-hash cache; the real model (qwen_descriptions' Qwen3.5-9B loader) loads on the first miss."""

    def __init__(self, path, generate=None):
        self.path, self.generate, self.meta, self.cache = Path(path), generate, None, {}
        if self.path.exists():
            for line in open(self.path):
                r = json.loads(line)
                self.cache[r["key"]] = r

    def _qwen(self):
        import torch
        from qwen_descriptions.observe import load_model
        model, self.meta = load_model()
        self.meta["generation"] = {**self.meta["generation"], "max_new_tokens": MAX_NEW_TOKENS}

        def generate(prompt):
            torch.cuda.reset_peak_memory_stats()
            text, s, n_in, n_out, _ = model([("text", prompt)], max_new_tokens=MAX_NEW_TOKENS)
            return {"raw_response": text, "generate_s": round(s, 2), "input_tokens": n_in, "output_tokens": n_out,
                    "hit_max_tokens": n_out >= MAX_NEW_TOKENS,
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        return generate

    def __call__(self, prompt, kind, item):
        from qwen_descriptions.report import parse
        key = sha256(prompt.encode())
        if key not in self.cache:
            if self.generate is None:
                self.generate = self._qwen()
            rec = {"key": key, "kind": kind, "item": item, "prompt": prompt, **self.generate(prompt),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            self.cache[key] = rec
            print(f"  {kind} {item}: {rec.get('input_tokens')} in, {rec.get('output_tokens')} out, "
                  f"{rec.get('generate_s')} s", flush=True)
        rec = self.cache[key]
        obj, how = parse(rec["raw_response"])
        return obj, how, rec


def step_text(s, sids, dense=None):
    lines = [f"Step {s['step_id']}: {s['step_name']}", f"  anatomical target: {s['anatomical_target']}",
             f"  description: {s['description']}", f"  actions: {'; '.join(s['actions'])}",
             f"  instruments: {'; '.join(s['instruments']) or 'not documented'}",
             f"  spatial details: {'; '.join(s['spatial_details']) or 'not documented'}",
             f"  endoscope angle (degrees): {', '.join(map(str, s['endoscope_angle_degrees'])) or 'not restated'}",
             f"  source sentences: {', '.join(sids)}",
             f"  reviewer uncertainties: {'; '.join(s['uncertainties']) or 'none'}"]
    for f in STEP_FIELDS if dense else ():
        if f.startswith("relation_to"):
            continue
        lines.append(f"  {f}: " + " | ".join(f"{c.get('text')} [{c.get('basis')}]" for c in dense.get(f) or []
                                             if isinstance(c, dict)))
    return "\n".join(lines)


def run(case, outputs="outputs", run_name="v1", generate=None):
    src = Path(outputs) / case / "note_steps" / "v1"
    out = Path(outputs) / case / "note_densification" / run_name
    out.mkdir(parents=True, exist_ok=True)
    note_path, steps_path = src / "note.txt", src / "steps_reviewed.json"
    note = note_path.read_text()
    reviewed = json.load(open(steps_path))
    if reviewed["status"] != "ok":
        raise SystemExit(f"steps_reviewed.json status is {reviewed['status']}")
    steps = reviewed["steps"]
    if [s["step_id"] for s in steps] != list(range(1, len(steps) + 1)):
        raise SystemExit("reviewed step IDs are not consecutive from 1")
    sents = sentences(note)
    has_side = bool(SIDE.search(note))
    sent_text = "\n".join(f"{i}: {t}" for i, t in sents)
    sids = {}
    for s in steps:
        per = source_sentences(s["source_text"], sents)
        if not all(per):
            raise SystemExit(f"step {s['step_id']}: a source passage is not in note.txt")
        sids[s["step_id"]] = sorted({i for ids in per for i in ids}, key=lambda x: int(x[1:]))
    step_list = "\n".join(f"Step {s['step_id']}: {s['step_name']} (target: {s['anatomical_target']}; sources "
                          f"{', '.join(sids[s['step_id']])})" for s in steps)
    llm = LLM(out / "requests.jsonl", generate)
    tpl_d, tpl_r = template("densify_v1"), template("relate_v1")

    def ask(prompt, kind, item, check):
        obj, how, rec = llm(prompt, kind, item)
        errors, warnings = check(obj)
        if rec["hit_max_tokens"]:
            errors.insert(0, "hit max_new_tokens (truncated)")
        if obj is not None and not rec["hit_max_tokens"]:
            return obj, how, rec, errors, warnings, None
        first = {"request": rec["key"], "errors": errors}
        obj, how, rec = llm(prompt + RETRY_NOTE, kind, item + " (retry)")
        errors, warnings = check(obj)
        if rec["hit_max_tokens"]:
            errors.insert(0, "hit max_new_tokens (truncated)")
        return obj, how, rec, errors, warnings, first

    dense = []
    for s in steps:
        i = s["step_id"]
        prompt = (tpl_d.replace("{{SENTENCES}}", sent_text).replace("{{STEP_LIST}}", step_list)
                  .replace("{{STEP}}", step_text(s, sids[i])))
        # a documented claim may cite this step's sentences or its neighbours' (shared sentences)
        own = set(sids[i]) | set(sids.get(i - 1, [])) | set(sids.get(i + 1, []))
        obj, how, rec, errors, warnings, first = ask(prompt, "densify", f"step {i}",
                                                     lambda o: check_claims(o, STEP_FIELDS, sents, has_side, own))
        dense.append({"step_id": i, "step_name": s["step_name"], "anatomical_target": s["anatomical_target"],
                      "documented": {**{k: s[k] for k in DOCUMENTED}, "source_sentences": sids[i],
                                     "reviewer_uncertainties": s["uncertainties"]},
                      "expected": {f: (obj or {}).get(f) for f in STEP_FIELDS},
                      "request": rec["key"], "json": how, "first_attempt": first,
                      "validation": {"errors": errors, "warnings": warnings}})

    pairs = []
    for a, b in zip(steps, steps[1:]):
        da, db = dense[a["step_id"] - 1], dense[b["step_id"] - 1]
        prompt = (tpl_r.replace("{{SENTENCES}}", sent_text)
                  .replace("{{STEP_A}}", step_text(a, sids[a["step_id"]], da["expected"]))
                  .replace("{{STEP_B}}", step_text(b, sids[b["step_id"]], db["expected"])))
        obj, how, rec, errors, warnings, first = ask(prompt, "relate", f"steps {a['step_id']}-{b['step_id']}",
                                                     lambda o: check_pair(o, sents, has_side))
        pairs.append({"steps": [a["step_id"], b["step_id"]], "names": [a["step_name"], b["step_name"]],
                      **{k: (obj or {}).get(k) for k in ("structures", "structures_explanation", "spatial_relationship",
                                                         "change_linkage", "distinguishing_evidence",
                                                         "visual_difficulty", "difficulty_reason")},
                      "request": rec["key"], "json": how, "first_attempt": first,
                      "validation": {"errors": errors, "warnings": warnings}})

    inputs = {str(note_path): sha256(note_path.read_bytes()), str(steps_path): sha256(steps_path.read_bytes())}
    common = {"case": case, "schema_version": 1, "inputs": inputs, "bases": {
        "documented": "stated in the operative note (cite sentence IDs in note_sentences.json)",
        "general_knowledge": "general anatomical or procedural knowledge, not patient-specific",
        "inferred_visual": "expected appearance in endoscopic video; an expectation, not an observation"}}
    write_json({"case": case, "sentences": [{"id": i, "text": t} for i, t in sents]}, out / "note_sentences.json")
    write_json({**common, "steps": dense}, out / "densified_steps.json")
    write_json({**common, "pairs": pairs}, out / "step_relationships.json")
    items = [(f"step {d['step_id']}", d["validation"]) for d in dense] + \
            [(f"steps {p['steps'][0]}-{p['steps'][1]}", p["validation"]) for p in pairs]
    validation = {"case": case, "sequence_unchanged": [d["step_id"] for d in dense] == [s["step_id"] for s in steps]
                  and [d["step_name"] for d in dense] == [s["step_name"] for s in steps],
                  "n_steps": len(dense), "n_pairs": len(pairs), "note_states_side": has_side,
                  "items_with_errors": sum(bool(v["errors"]) for _, v in items),
                  "n_errors": sum(len(v["errors"]) for _, v in items),
                  "n_warnings": sum(len(v["warnings"]) for _, v in items),
                  "basis_counts": basis_counts(dense, pairs), "items": dict(items)}
    write_json(validation, out / "validation.json")
    from .report import write_report
    write_report(case, steps, dense, pairs, sents, validation, out)
    used = [llm.cache[x[k]["request"] if k == "first_attempt" else x[k]] for x in dense + pairs
            for k in ("request", "first_attempt") if x[k]]
    write_json({"case": case, "run": run_name, "git_revision": git_revision(Path(__file__).resolve().parent),
                "inputs": inputs, "prompts": {n: sha256((PROMPTS / f"{n}.md").read_bytes()) for n in ("densify_v1", "relate_v1")},
                "model": llm.meta or "all responses from requests.jsonl cache (model not loaded in this run)",
                "max_new_tokens": MAX_NEW_TOKENS,
                "not_read": ["video descriptions", "embeddings", "ground truth", "images or video"],
                "stats": {"requests": len(used), "generate_s": round(sum(r.get("generate_s", 0) for r in used), 1),
                          "truncated": sum(bool(r.get("hit_max_tokens")) for r in used),
                          "retried": sum(bool(x["first_attempt"]) for x in dense + pairs)}}, out / "manifest.json")
    print(json.dumps({k: validation[k] for k in ("sequence_unchanged", "items_with_errors", "n_errors", "n_warnings",
                                                 "basis_counts")}), flush=True)
    return dense, pairs, validation


def basis_counts(dense, pairs):
    n = {}
    for obj in [d["expected"] for d in dense] + pairs:
        for v in obj.values():
            for c in v if isinstance(v, list) else []:
                if isinstance(c, dict):
                    n[c.get("basis")] = n.get(c.get("basis"), 0) + 1
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    run(a.case, a.outputs, a.run)


if __name__ == "__main__":
    main()
