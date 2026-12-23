"""Qwen3.5-9B text-only compatibility of each atomic interval with every reviewed operative-note step.

    aa-compat --cases case_a case_b    # vlm_qwen35 env -> outputs/<case>/reasoning/v1/compat.json

Reads evidence.json (aa-evidence) and steps_reviewed.json. Intervals with usable evidence are shuffled
(fixed seed), given opaque IDs and scored BATCH at a time; no V-JEPA, DINO, absolute time or expected
step position is shown. Intervals without usable evidence get a neutral vector (all 2) programmatically.
Every request is cached in compat_requests.jsonl (key = SHA-256 of the prompt) and never repeated.
Intervals whose result is missing or invalid in a batch are re-asked alone once; if still invalid they
get the neutral vector and a flag. Reuses qwen_descriptions' model loader (same checkpoint, INT8,
greedy decoding, thinking off). No images are sent.
"""
import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

PROMPT_VERSION = "compat_v1"
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / f"{PROMPT_VERSION}.md"
BATCH = 4
SEED = 0
MAX_NEW_TOKENS = 1024
NEUTRAL = 2
SUFFICIENCY = ("none", "limited", "moderate", "strong")


def template():
    return re.search(r"```text\n(.*?)\n```", PROMPT_FILE.read_text(), re.S).group(1)


def render_steps(steps):
    lines = []
    for s in steps:
        lines.append(f"Step {s['step_id']}: {s['step_name']}\n  target: {s['anatomical_target']}\n"
                     f"  summary: {s['description']}\n  actions: {'; '.join(s['actions'])}\n"
                     f"  spatial: {'; '.join(s['spatial_details']) or 'not documented'}\n"
                     f"  expected change: {s['expected_anatomical_change'] or 'not documented'}")
    return "\n".join(lines)


def render_interval(iv, oid):
    t0 = iv["start_s"]
    labels = {(f["clip"], f["label"]): f"f{k}" for k, f in enumerate(iv["frames"], 1)}
    out = [f"Interval {oid} (duration {iv['duration_s']:.1f} s)"]
    for f in iv["frames"]:
        ins = f.get("instrument")
        ins = "none visible" if not ins else f"entry {ins.get('entry')}; interaction {ins.get('interaction_region')}" \
            if isinstance(ins, dict) else str(ins)
        flag = "" if f["usable"] else " [frame flagged dark/blurred]"
        out.append(f"  {labels[(f['clip'], f['label'])]} t+{f['time_s'] - t0:.1f}s{flag}: tissue: {f.get('tissue')}; "
                   f"openings: {f.get('cavities_openings')}; instrument: {ins}; blood: {f.get('blood')}; visibility: "
                   f"{f.get('visibility')}; tissue observable: {f.get('tissue_observable')}; change from previous: "
                   f"{f.get('change_from_previous')}")
    for c in iv["claims"] + iv["weak_claims"]:
        if c["kind"] == "change_from_previous":
            continue                                          # already shown on the frame
        fr = ",".join(labels.get((c["clip"], l), "?") for l in c["frames"])
        out.append(f"  {c['kind']} ({fr}){' (weak)' if c['weak'] else ''}: {c['text']}")
    return "\n".join(out)


def plan(ev, batch=BATCH, seed=SEED):
    """[[(interval, opaque id)]] for intervals with usable evidence, shuffled."""
    ivs = [iv for iv in ev["intervals"] if iv["has_usable_evidence"]]
    random.Random(seed).shuffle(ivs)
    tagged = [(iv, f"V{k:02d}") for k, iv in enumerate(ivs, 1)]
    return [tagged[i:i + batch] for i in range(0, len(tagged), batch)]


def build_prompt(tpl, steps, group):
    n = len(steps)
    return (tpl.replace("{{N_STEPS}}", str(n)).replace("{{STEPS}}", render_steps(steps))
            .replace("{{INTERVALS}}", "\n\n".join(render_interval(iv, oid) for iv, oid in group)))


def validate(obj, ids, n):
    """({opaque id: result}, errors). Invalid or missing intervals are left out of the dict."""
    if not isinstance(obj, dict) or not isinstance(obj.get("results"), list):
        return {}, ["response has no 'results' list"]
    good, errors, seen = {}, [], set()
    for r in obj["results"]:
        rid = r.get("id") if isinstance(r, dict) else None
        if rid not in ids:
            errors.append(f"unknown interval id {rid!r}")
            continue
        if rid in seen:
            errors.append(f"{rid}: duplicate result")
            good.pop(rid, None)
            continue
        seen.add(rid)
        sc = r.get("scores")
        if not (isinstance(sc, list) and len(sc) == n and all(isinstance(x, int) and 0 <= x <= 4 for x in sc)):
            errors.append(f"{rid}: scores must be {n} integers 0-4, got {sc!r}"[:200])
            continue
        if r.get("evidence") not in SUFFICIENCY:
            errors.append(f"{rid}: evidence {r.get('evidence')!r} not in {list(SUFFICIENCY)} (kept)")
        good[rid] = {"scores": sc, "evidence": r.get("evidence"), "why": r.get("why")}
    errors += [f"{i}: no result" for i in ids if i not in seen]
    return good, errors


class Scorer:
    def __init__(self, cache_path):
        self.cache_path, self.model, self.meta = cache_path, None, None
        self.cache = {}
        if cache_path.exists():
            for line in open(cache_path):
                r = json.loads(line)
                self.cache[r["key"]] = r

    def __call__(self, prompt, ids, n, check=None):
        """check(obj, ids) -> (good, errors); defaults to the compat_v1 validator."""
        from qwen_descriptions.report import parse
        key = hashlib.sha256(prompt.encode()).hexdigest()
        if key not in self.cache:
            import torch
            if self.model is None:
                from qwen_descriptions.observe import load_model
                self.model, self.meta = load_model()
                self.meta["generation"] = {**self.meta["generation"], "max_new_tokens": MAX_NEW_TOKENS}
            torch.cuda.reset_peak_memory_stats()
            text, gen_s, n_in, n_out, _ = self.model([("text", prompt)], max_new_tokens=MAX_NEW_TOKENS)
            rec = {"key": key, "ids": ids, "raw_response": text, "generate_s": round(gen_s, 2), "input_tokens": n_in,
                   "output_tokens": n_out, "hit_max_tokens": n_out >= MAX_NEW_TOKENS,
                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(self.cache_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            self.cache[key] = rec
            print(f"  request {ids}: {n_out} tokens, {gen_s:.0f} s", flush=True)
        rec = self.cache[key]
        obj, how = parse(rec["raw_response"])
        good, errors = check(obj, ids) if check else validate(obj, ids, n)
        if rec["hit_max_tokens"]:
            errors.insert(0, "hit max_new_tokens (truncated)")
        return good, errors, rec, how


def model_settings_text():
    from qwen_descriptions.observe import model_settings
    m = model_settings()
    m["generation"] = {**m["generation"], "max_new_tokens": MAX_NEW_TOKENS}
    return m


def score_case(case, outputs="outputs", run="v1"):
    out = Path(outputs) / case / "reasoning" / run
    ev = json.load(open(out / "evidence.json"))
    steps = json.load(open(Path(outputs) / case / "note_steps" / "v1" / "steps_reviewed.json"))["steps"]
    n, tpl = len(steps), template()
    scorer = Scorer(out / "compat_requests.jsonl")
    results, log = {}, []
    groups = plan(ev)
    print(f"{case}: {sum(map(len, groups))} intervals with evidence in {len(groups)} requests, "
          f"{len(ev['intervals']) - sum(map(len, groups))} neutral", flush=True)
    for group in groups:
        ids = [oid for _, oid in group]
        good, errors, rec, how = scorer(build_prompt(tpl, steps, group), ids, n)
        log.append({"key": rec["key"], "ids": ids, "json": how, "errors": errors})
        for iv, oid in group:
            if oid in good:
                results[iv["id"]] = {**good[oid], "source": "qwen", "request": rec["key"], "batch": ids}
                continue
            g1, e1, r1, h1 = scorer(build_prompt(tpl, steps, [(iv, oid)]), [oid], n)   # re-ask alone once
            log.append({"key": r1["key"], "ids": [oid], "json": h1, "errors": e1, "retry": True})
            results[iv["id"]] = ({**g1[oid], "source": "qwen (single retry)", "request": r1["key"], "batch": [oid]}
                                 if oid in g1 else {"scores": [NEUTRAL] * n, "evidence": None, "why": None,
                                                    "source": "neutral (invalid response)", "flags": e1})
    opaque = {iv["id"]: oid for g in groups for iv, oid in g}
    rows = []
    for iv in ev["intervals"]:
        r = results.get(iv["id"]) or {"scores": [NEUTRAL] * n, "evidence": "none", "why": None,
                                      "source": "neutral (no usable evidence)", "flags": iv["flags"]}
        rows.append({"id": iv["id"], "opaque_id": opaque.get(iv["id"]), "start_s": iv["start_s"],
                     "end_s": iv["end_s"], "duration_s": iv["duration_s"], **r})
    used = [scorer.cache[l["key"]] for l in log]
    uniq = {r["key"]: r for r in used}.values()
    res = {"case": case, "schema_version": 1, "prompt_version": PROMPT_VERSION,
           "prompt_sha256": hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest(),
           "batch": BATCH, "seed": SEED, "neutral_score": NEUTRAL, "step_ids": [s["step_id"] for s in steps],
           "step_names": [s["step_name"] for s in steps], "model": scorer.meta or model_settings_text(), "intervals": rows,
           "matrix": [r["scores"] for r in rows], "requests": log,
           "stats": {"requests": len(list(uniq)), "generate_s": round(sum(r["generate_s"] for r in uniq), 1),
                     "output_tokens": sum(r["output_tokens"] for r in uniq),
                     "max_input_tokens": max((r["input_tokens"] for r in uniq), default=None),
                     "truncated": sum(r["hit_max_tokens"] for r in uniq),
                     "peak_vram_gb": max((r["peak_vram_gb"] for r in uniq), default=None),
                     "sources": {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})}},
           "not_shown_to_model": ["V-JEPA scores", "DINO distances", "absolute surgery time or interval order",
                                  "expected step position", "ground truth"]}
    json.dump(res, open(out / "compat.json", "w"), indent=1)
    print(f"{case}: {json.dumps(res['stats'])}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    a = p.parse_args()
    for case in a.cases:
        score_case(case, a.outputs, a.run)


if __name__ == "__main__":
    main()
