"""Semantic consistency checking and refinement of numerical micro-clip groupings (Qwen3.5-9B, text only).

    aa-semantic-refinement --case case_a    # vlm_qwen35 env -> outputs/<case>/semantic_refinement/v1/

For each starting hypothesis (default: dp:vjepa+dino from numerical_grouping v1; case_a and case_b v1 also ran
cpd:vjepa), iterate:
  1. signature + internal consistency per group (prompts/signature_v1.md) from the cached observations of
     its clips, in time order;
  2. continuation / distinct / insufficient per adjacent pair (prompts/compare_v1.md) from both signatures,
     the raw observations within 10 s of the junction and the numerical edge percentiles;
  3. apply splits and merges that pass the rules in refine.py; regenerate signatures of changed groups.
At most MAX_ITER rounds of changes, then one final assessment round. Every request is cached by prompt hash
(requests.jsonl), so reruns repeat no generation. No annotations, notes, images or video are read.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from alignment_common.provenance import git_revision
from alignment_common.timeline import write_json

from .evidence import MAX_CHARS, edge_numerics, load, render_group, render_junction
from .refine import apply, check_compare, check_signature, edges_of, merge_proposal, split_proposal

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
STARTS = ("dp:vjepa+dino",)
MAX_ITER = 3
MAX_NEW_TOKENS = 1536
HARD_MAX_CHARS = 64000     # a group whose most compact rendering is longer is not sent (GPU memory)


def template(name):
    return re.search(r"```text\n(.*?)\n```", (PROMPTS / f"{name}.md").read_text(), re.S).group(1)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qwen():
    """generate(prompt) -> record fields, using qwen_descriptions' Qwen3.5-9B loader (INT8, greedy, thinking off)."""
    import torch
    from qwen_descriptions.observe import load_model
    model, meta = load_model()
    meta["generation"] = {**meta["generation"], "max_new_tokens": MAX_NEW_TOKENS}

    def generate(prompt):
        torch.cuda.reset_peak_memory_stats()
        try:
            text, s, n_in, n_out, _ = model([("text", prompt)], max_new_tokens=MAX_NEW_TOKENS)
        except torch.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            return {"error": f"CUDA out of memory: {str(e)[:120]}"}
        return {"raw_response": text, "generate_s": round(s, 2), "input_tokens": n_in, "output_tokens": n_out,
                "hit_max_tokens": n_out >= MAX_NEW_TOKENS,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    return generate, meta


class LLM:
    """Prompt-hash cache over a generate function (the real model is loaded on the first uncached prompt)."""

    def __init__(self, cache_path, generate=None):
        self.path, self.generate, self.meta, self.cache = Path(cache_path), generate, None, {}
        if self.path.exists():
            for line in open(self.path):
                r = json.loads(line)
                self.cache[r["key"]] = r

    def __call__(self, prompt, kind):
        from qwen_descriptions.report import parse
        key = hashlib.sha256(prompt.encode()).hexdigest()
        if key not in self.cache:
            if self.generate is None:
                self.generate, self.meta = qwen()
            out = self.generate(prompt)
            if "error" in out:                          # not cached: a rerun retries it
                return None, "error", {"key": key, **out}
            rec = {"key": key, "kind": kind, **out, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            self.cache[key] = rec
            print(f"  {kind}: {rec.get('input_tokens')} in, {rec.get('output_tokens')} out, {rec.get('generate_s')} s",
                  flush=True)
        rec = self.cache[key]
        obj, how = parse(rec["raw_response"])
        return obj, how, rec


def gkey(group):
    return f"{group[0]}..{group[-1]}"


class Assessor:
    def __init__(self, ctx, llm):
        self.ctx, self.llm, self.sigs, self.cmps = ctx, llm, {}, {}
        self.tpl_sig, self.tpl_cmp = template("signature_v1"), template("compare_v1")

    def span(self, group):
        c = self.ctx["clips"]
        a, b = c[self.ctx["pos"][group[0]]], c[self.ctx["pos"][group[-1]]]
        return {"start_s": a["start_s"], "end_s": b["end_s"], "recording_start_s": a["rec_start_s"],
                "recording_end_s": b["rec_end_s"], "duration_s": b["end_s"] - a["start_s"]}

    def signature(self, group):
        k = gkey(group)
        if k in self.sigs:
            return self.sigs[k]
        text, labels, level = render_group(self.ctx, group)
        s = {"key": k, "clips": group, **self.span(group), "compaction_level": level, "evidence_chars": len(text)}
        if len(text) > HARD_MAX_CHARS:
            s.update(record=None, errors=[f"evidence too long ({len(text)} chars) to send"], request=None)
        else:
            prompt = (self.tpl_sig.replace("{{N_CLIPS}}", str(len(group)))
                      .replace("{{DURATION}}", f"{s['duration_s']:.1f}").replace("{{EVIDENCE}}", text))
            obj, how, rec = self.llm(prompt, "signature")
            r, errors = check_signature(obj, len(group))
            if rec.get("hit_max_tokens"):
                errors.insert(0, "hit max_new_tokens (truncated)")
            if rec.get("error"):
                errors.insert(0, rec["error"])
            sup = (r or {}).get("signature", {}).get("support") or []
            s.update(record=r, errors=errors, request=rec["key"], json=how,
                     support=[{"label": x, **labels[x]} for x in sup if isinstance(x, str) and x in labels],
                     unknown_support=[x for x in sup if not (isinstance(x, str) and x in labels)],
                     tags={f"c{i}": c for i, c in enumerate(group, 1)})
        self.sigs[k] = s
        return s

    def compare(self, a, b):
        k = f"{gkey(a)}|{gkey(b)}"
        if k in self.cmps:
            return self.cmps[k]
        sa, sb = self.signature(a), self.signature(b)
        text, labels, level = render_junction(self.ctx, a, b)
        num = edge_numerics(self.ctx, a, b)
        prompt = (self.tpl_cmp.replace("{{SIG_A}}", sig_text(sa)).replace("{{SIG_B}}", sig_text(sb))
                  .replace("{{JUNCTION}}", text).replace("{{NUMERIC}}", numeric_text(num)))
        obj, how, rec = self.llm(prompt, "compare")
        r, errors = check_compare(obj)
        if rec.get("hit_max_tokens"):
            errors.insert(0, "hit max_new_tokens (truncated)")
        if rec.get("error"):
            errors.insert(0, rec["error"])
        self.cmps[k] = {"key": k, "left": sa["key"], "right": sb["key"], "edge": num["edge"],
                        "time_s": self.ctx["clips"][num["edge"] + 1]["start_s"], "numerics": num,
                        "junction_compaction_level": level, "junction_labels": labels, "record": r,
                        "errors": errors, "request": rec["key"], "json": how}
        return self.cmps[k]


def sig_text(s):
    if not s.get("record"):
        return "unavailable (no valid signature for this segment)"
    return json.dumps({k: v for k, v in s["record"]["signature"].items() if k != "support"}, indent=1)


def numeric_text(n):
    v = f"{n['vjepa_k2_pct']:.0%} percentile" + (" (few feature samples; unreliable)" if n["vjepa_insufficient"] else "")
    d = ("unavailable (no anchor frames near the junction)" if n["dino_change_pct"] is None else
         f"{n['dino_change_pct']:.0%} percentile" + (" (compares frames several clips apart)" if n["dino_bridged"] else ""))
    return (f"motion-feature change at the junction: {v}\n"
            f"anatomy-appearance change at the junction: {d}\n"
            "(percentiles among all clip junctions of this video; 100% = largest change)")


def edge_info(ctx, e, hyp):
    c = ctx["clips"]
    status = {b["edge"]: b["status"] for b in hyp["boundaries"] + hyp["alternatives"]}.get(e)
    return {"edge": e, "time_s": c[e + 1]["start_s"], "recording_time_s": c[e + 1]["rec_start_s"],
            "left_clip": c[e]["clip_id"], "right_clip": c[e + 1]["clip_id"],
            "status_in_start": status or "none"}


def refine(ctx, A, hyp):
    pos = ctx["pos"]
    groups = [list(g["clips"]) for g in hyp["groups"]]
    assert edges_of(groups, pos) == [b["edge"] for b in hyp["boundaries"]], "groups disagree with boundaries"
    locked, iterations, revisions = set(), [], []
    for it in range(MAX_ITER + 1):
        sigs = [A.signature(g) for g in groups]
        cmps = [A.compare(groups[i], groups[i + 1]) for i in range(len(groups) - 1)]
        splits, merges, entry = {}, [], {"iteration": it, "groups": [s["key"] for s in sigs], "split_review": [],
                                          "merge_review": []}
        for i, s in enumerate(sigs):
            offs, why = split_proposal(s["record"])
            c = (s["record"] or {}).get("consistency", {})
            entry["split_review"].append({"group": s["key"], "decision": c.get("decision"), "evidence": c.get("evidence"),
                                          "proposed": bool(offs), "not_actionable_because": why})
            if offs:
                splits[i] = offs
        for i, c in enumerate(cmps):
            ok, why = merge_proposal(c["record"])
            r = c["record"] or {}
            entry["merge_review"].append({"pair": c["key"], "edge": c["edge"], "relation": r.get("relation"),
                                          "evidence": r.get("evidence"), "proposed": ok, "not_actionable_because": why})
            if ok:
                merges.append(i)
        if it == MAX_ITER or not (splits or merges):
            entry["applied"], entry["blocked"] = [], []
            entry["final_assessment"] = True
            entry["pending_unapplied"] = bool(splits or merges)
            iterations.append(entry)
            break
        new, applied, blocked = apply(groups, splits, merges, pos, locked)
        entry["blocked"] = [{"kind": k, **edge_info(ctx, e, hyp), "reason": why} for k, e, why in blocked]
        entry["applied"] = []
        for kind, e, gi in applied:
            src = sigs[gi[0]] if kind == "split" else cmps[gi[0]]
            rec = src["record"]
            why = ({k: rec["consistency"].get(k) for k in ("decision", "split_basis", "evidence", "reason",
                                                            "changes_explained_by", "multiple_interventions")}
                   if kind == "split" else {k: rec.get(k) for k in ("relation", "basis", "evidence", "reason", "alternative")})
            r = {"id": f"r{len(revisions) + 1}", "iteration": it, "kind": kind, **edge_info(ctx, e, hyp),
                 "groups_before": [gkey(groups[i]) for i in gi], "source": src["key"],
                 "model_judgement": why, "numerics": ctx["edges"][e]}
            revisions.append(r)
            entry["applied"].append(r["id"])
        iterations.append(entry)
        groups = new
    return groups, iterations, revisions


def grouping_doc(ctx, A, groups, hyp):
    return {"n_groups": len(groups), "groups": [{**{k: v for k, v in A.signature(g).items() if k in (
        "key", "clips", "start_s", "end_s", "recording_start_s", "recording_end_s", "duration_s")},
        "consistency_decision": ((A.signature(g)["record"] or {}).get("consistency") or {}).get("decision")}
        for g in groups],
        "boundaries": [edge_info(ctx, e, hyp) for e in edges_of(groups, ctx["pos"])]}


def run(case, outputs="outputs", run_name="v1", starts=STARTS, generate=None):
    out = Path(outputs) / case / "semantic_refinement" / run_name
    out.mkdir(parents=True, exist_ok=True)
    ctx = load(case, outputs)
    llm = LLM(out / "requests.jsonl", generate)
    A = Assessor(ctx, llm)
    hyps = {h["id"]: h for h in ctx["groupings"]["hypotheses"]}
    res = []
    for sid in starts:
        print(f"{case} {sid}: {hyps[sid]['n_groups']} groups", flush=True)
        final, iterations, revisions = refine(ctx, A, hyps[sid])
        orig = grouping_doc(ctx, A, [g["clips"] for g in hyps[sid]["groups"]], hyps[sid])
        ref = grouping_doc(ctx, A, final, hyps[sid])
        oe, re_ = {b["edge"] for b in orig["boundaries"]}, {b["edge"] for b in ref["boundaries"]}
        res.append({"start": sid, "original": orig, "refined": ref,
                    "added_boundaries": sorted(re_ - oe), "removed_boundaries": sorted(oe - re_),
                    "iterations": iterations, "revisions": revisions,
                    "converged": not iterations[-1]["pending_unapplied"]})
    write_json({"schema_version": 1, "case": case, "time_axis": "processed (V-JEPA) seconds unless prefixed recording_",
                "starts": res}, out / "refined_groupings.json")
    write_json({"case": case, "signatures": list(A.sigs.values())}, out / "signatures.json")
    write_json({"case": case, "comparisons": list(A.cmps.values())}, out / "comparisons.json")
    used = {r for s in A.sigs.values() for r in [s.get("request")] if r} | {c["request"] for c in A.cmps.values()}
    reqs = [llm.cache[k] for k in used if k in llm.cache]
    from .report import write_report
    write_report(ctx, res, A, out)
    manifest = {
        "case": case, "run": run_name, "git_revision": git_revision(Path(__file__).resolve().parent),
        "inputs": {str(p): sha256(p) for p in ctx["paths"].values()},
        "prompts": {n: sha256(PROMPTS / f"{n}.md") for n in ("signature_v1", "compare_v1")},
        "model": llm.meta or "all responses from requests.jsonl cache (model not loaded in this run)",
        "parameters": {"starts": list(starts), "max_iter": MAX_ITER, "max_new_tokens": MAX_NEW_TOKENS,
                       "max_chars": MAX_CHARS, "hard_max_chars": HARD_MAX_CHARS,
                       "merge_rule": "relation continuation, evidence moderate/strong, semantic basis",
                       "split_rule": "decision split at a clip edge, evidence moderate/strong, semantic basis",
                       "locks": "an edge revised once is never revised back; split groups skip merges that round"},
        "derived_observation_records": ctx["derived"], "unresolved_observation_records": ctx["unresolved"],
        "stats": {"requests": len(reqs), "generate_s": round(sum(r.get("generate_s", 0) for r in reqs), 1),
                  "max_input_tokens": max((r.get("input_tokens", 0) for r in reqs), default=None),
                  "truncated": sum(bool(r.get("hit_max_tokens")) for r in reqs),
                  "invalid_signatures": sum(s["record"] is None for s in A.sigs.values()),
                  "invalid_comparisons": sum(c["record"] is None for c in A.cmps.values())},
        "not_read": ["operative notes", "ground truth", "evaluation outputs", "images or video"],
        "frozen_predictions": {"file": "refined_groupings.json", "sha256": sha256(out / "refined_groupings.json")}}
    write_json(manifest, out / "manifest.json")
    print(json.dumps(manifest["stats"]), flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    p.add_argument("--starts", nargs="+", default=list(STARTS))
    a = p.parse_args()
    run(a.case, a.outputs, a.run, a.starts)


if __name__ == "__main__":
    main()
