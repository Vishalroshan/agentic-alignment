"""Operative-note alignment and note-guided refinement of semantically refined video groups (Qwen3.5-9B, text only).

    aa-procedural-alignment --case case_a    # vlm_qwen35 env -> outputs/<case>/procedural_alignment/v1/
    aa-procedural-alignment --case case_a --run v2 --notes-run v2 --variants original   # v2: extract_v2 steps only

Four configurations: {cpd:vjepa (9 groups), dp:vjepa+dino (23 groups)} x {original steps, V2 densified notes}.
Per configuration:
  1. compatibility of every group with every documented step (prompts/compat_v1.md; one request per group and note
     variant, shared across starts);
  2. initial soft-order alignment (align.py), boundaries unchanged;
  3. one note-guided refinement round: merge review of nominated neighbours (prompts/merge_v1.md) and split review
     of groups compatible with several steps (prompts/split_v1.md); revisions need cited observed frames;
  4. fresh signatures (semantic_refinement signature_v1) and compatibility for modified groups only; final alignment.
  5. "+fixed" config per configuration: the same groups and compatibility decoded with exactly one contiguous
     segment per documented step, in note order (align.align_fixed; no extra requests).
Every request is cached by prompt hash; semantic_refinement's cache is read (never written) so unchanged signatures are
not regenerated. No annotations, evaluation outputs, images or video are read; no embeddings are extracted.
"""
import argparse
import hashlib
import json
from pathlib import Path

from alignment_common.provenance import git_revision
from alignment_common.timeline import write_json
from semantic_refinement.evidence import edge_numerics, load, render_group, render_junction
from semantic_refinement.run import LLM, Assessor, gkey, numeric_text, sig_text

from . import align as AL
from .notes import load_notes

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
STARTS = ("dp:vjepa+dino",)   # semantic_refinement v1 passes on only this start (v1 alignment also ran cpd:vjepa)
VARIANTS = ("original", "v2")
FROZEN = ("compatibility.json", "alignments.json", "refinements.json", "final_segmentation.json")


def template(name):
    import re
    return re.search(r"```text\n(.*?)\n```", (PROMPTS / f"{name}.md").read_text(), re.S).group(1)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edge_lines(ctx, g):
    """Change lines between consecutive clips of a group, as given to the split prompt."""
    el = []
    for k in range(1, len(g)):
        n = ctx["edges"][ctx["pos"][g[k - 1]]]
        d = "unavailable" if n["dino_change_pct"] is None else f"{n['dino_change_pct']:.0%}"
        el.append(f"c{k}|c{k + 1}: motion-feature change {n['vjepa_k2_pct']:.0%}"
                  + (" (few samples)" if n["vjepa_insufficient"] else "") + f"; anatomy-appearance change {d}")
    return el


class Aligner:
    def __init__(self, ctx, llm, notes):
        self.ctx, self.llm, self.notes = ctx, llm, notes
        self.A = Assessor(ctx, llm)
        self.tpl = {n: template(n) for n in ("compat_v1", "merge_v1", "split_v1")}
        self.compat_cache = {}

    def ask(self, prompt, kind):
        obj, how, rec = self.llm(prompt, kind)
        errs = (["hit max_new_tokens (truncated)"] if rec.get("hit_max_tokens") else []) + \
               ([rec["error"]] if rec.get("error") else [])
        return obj, how, rec["key"], errs

    def compat(self, group, variant):
        k = (variant, gkey(group))
        if k in self.compat_cache:
            return self.compat_cache[k]
        steps = self.notes[variant]
        s = self.A.signature(group)
        if not s.get("record"):
            r = {"group": k[1], "variant": variant, "assessments": {}, "errors": ["no valid signature; all steps unclear"],
                 "request": None, "valid": False}
        else:
            prompt = (self.tpl["compat_v1"].replace("{{SIGNATURE}}", sig_text(s))
                      .replace("{{DURATION}}", f"{s['duration_s']:.1f}")
                      .replace("{{STEPS}}", "\n\n".join(steps[i]["text"] for i in sorted(steps))))
            obj, how, key, errs = self.ask(prompt, f"compat:{variant}")
            a, e = AL.check_compat(obj, set(steps))
            r = {"group": k[1], "variant": variant, "assessments": a or {}, "valid": a is not None,
                 "segment_uncertainty": obj.get("segment_uncertainty") if isinstance(obj, dict) else None,
                 "errors": errs + e, "request": key, "json": how}
        self.compat_cache[k] = r
        return r

    def merge(self, a, b, step, variant):
        text, labels, level = render_junction(self.ctx, a, b)
        prompt = (self.tpl["merge_v1"].replace("{{STEP}}", self.notes[variant][step]["text"])
                  .replace("{{SIG_A}}", sig_text(self.A.signature(a))).replace("{{SIG_B}}", sig_text(self.A.signature(b)))
                  .replace("{{JUNCTION}}", text).replace("{{NUMERIC}}", numeric_text(edge_numerics(self.ctx, a, b))))
        obj, how, key, errs = self.ask(prompt, f"merge:{variant}")
        ok, why = AL.merge_ok(obj, labels)
        cited = [{"label": x, **labels[x]} for x in (obj.get("frames") or [] if isinstance(obj, dict) else []) if x in labels]
        return {"pair": f"{gkey(a)}|{gkey(b)}", "edge": self.ctx["pos"][a[-1]], "step": step, "response": obj,
                "accepted": ok, "not_accepted_because": why, "cited_frames": cited, "junction_compaction_level": level,
                "numerics": edge_numerics(self.ctx, a, b), "request": key, "json": how, "errors": errs}

    def split(self, g, steps, variant):
        text, labels, level = render_group(self.ctx, g)
        pos, edges = self.ctx["pos"], self.ctx["edges"]
        el = edge_lines(self.ctx, g)
        prompt = (self.tpl["split_v1"].replace("{{STEPS}}", "\n\n".join(self.notes[variant][s]["text"] for s in steps))
                  .replace("{{N_CLIPS}}", str(len(g))).replace("{{DURATION}}", f"{self.A.span(g)['duration_s']:.1f}")
                  .replace("{{EVIDENCE}}", text).replace("{{EDGES}}", "\n".join(el)))
        obj, how, key, errs = self.ask(prompt, f"split:{variant}")
        offs, why = AL.split_ok(obj, len(g), labels)
        cited = ([{"label": x, **labels[x]} for x in (obj.get("before") or []) + (obj.get("after") or []) if x in labels]
                 if isinstance(obj, dict) else [])
        return {"group": gkey(g), "steps": steps, "response": obj, "offsets": offs, "accepted": bool(offs),
                "not_accepted_because": why, "split_edges": [pos[g[o - 1]] for o in offs], "cited_frames": cited,
                "compaction_level": level, "numerics": {f"c{k}|c{k + 1}": edges[pos[g[k - 1]]] for k in range(1, len(g))},
                "request": key, "json": how, "errors": errs}

    def alignment(self, groups, variant):
        steps = set(self.notes[variant])
        comp = [self.compat(g, variant) for g in groups]
        E = [AL.emissions(c["assessments"], steps) for c in comp]
        return AL.alignment_doc(groups, E, steps, gkey), [c["assessments"] for c in comp]

    def segmentation(self, groups, rows):
        c = self.ctx["clips"]
        return {"n_groups": len(groups),
                "groups": [{"key": gkey(g), "clips": g, **self.A.span(g), "step": r["step"], "ambiguous": r["ambiguous"]}
                           for g, r in zip(groups, rows)],
                "boundaries": [{"edge": self.ctx["pos"][g[-1]], "time_s": c[self.ctx["pos"][g[-1]] + 1]["start_s"],
                                "recording_time_s": c[self.ctx["pos"][g[-1]] + 1]["rec_start_s"]} for g in groups[:-1]]}

    def fixed(self, c):
        """The same groups and compatibility as config c, decoded with exactly one contiguous segment per step."""
        out = {"id": c["id"] + "+fixed", "start": c["start"], "notes": c["notes"], "derived_from": c["id"],
               "refinement": c["refinement"]}
        steps = set(self.notes[c["notes"]])
        for ph in ("initial", "final"):
            groups = [g["clips"] for g in c[ph]["segmentation"]["groups"]]
            E = [AL.emissions(self.compat(g, c["notes"])["assessments"], steps) for g in groups]
            labels, total = AL.align_fixed(E, steps)
            if labels is None:
                raise SystemExit(f"{c['id']} {ph}: {len(groups)} groups < {len(steps)} steps; fixed decode impossible")
            runs, rows = [], []
            for g, s in zip(groups, labels):
                if rows and rows[-1]["step"] == s:
                    runs[-1] = runs[-1] + g
                else:
                    runs.append(list(g))
                    rows.append({"step": s, "ambiguous": False})
            out[ph] = {"alignment": {"total_score": round(total, 3), "decode": "one contiguous segment per step",
                                     "groups": [{"group": gkey(g), "step": s, "emission": e[s], "alternatives": [],
                                                 "ambiguous": False} for g, s, e in zip(groups, labels, E)],
                                     "unmatched_groups": [], "unmatched_steps": []},
                       "segmentation": self.segmentation(runs, rows)}
        return out

    def configure(self, start, groups, variant):
        init, assess = self.alignment(groups, variant)
        merges = [dict(self.merge(groups[i], groups[i + 1], s, variant), index=i)
                  for i, s in AL.merge_candidates(init["groups"], assess)]
        splits = [dict(self.split(groups[i], steps, variant), index=i)
                  for i, steps in AL.split_candidates(groups, assess)]
        new, applied, blocked = AL.apply(groups, {s["index"]: s["offsets"] for s in splits if s["accepted"]},
                                         [m["index"] for m in merges if m["accepted"]], self.ctx["pos"])
        final, _ = self.alignment(new, variant)
        before, after = {gkey(g) for g in groups}, {gkey(g) for g in new}
        e0, e1 = {self.ctx["pos"][g[-1]] for g in groups[:-1]}, {self.ctx["pos"][g[-1]] for g in new[:-1]}
        return {"id": f"{start}+{variant}", "start": start, "notes": variant,
                "initial": {"alignment": init, "segmentation": self.segmentation(groups, init["groups"])},
                "final": {"alignment": final, "segmentation": self.segmentation(new, final["groups"])},
                "refinement": {"merge_review": merges, "split_review": splits,
                               "applied": [{"kind": k, "edge": e, "time_s": self.ctx["clips"][e + 1]["start_s"],
                                            "recording_time_s": self.ctx["clips"][e + 1]["rec_start_s"],
                                            "groups_before": [gkey(groups[i]) for i in gi]} for k, e, gi in applied],
                               "blocked": [{"kind": k, "edge": e, "reason": w} for k, e, w in blocked],
                               "added_boundaries": sorted(e1 - e0), "removed_boundaries": sorted(e0 - e1),
                               "modified_groups": sorted(after - before)}}


def run(case, outputs="outputs", run_name="v1", generate=None, notes_run="v1", variants=VARIANTS):
    o = Path(outputs) / case
    out = o / "procedural_alignment" / run_name
    out.mkdir(parents=True, exist_ok=True)
    sg_dir = o / "semantic_refinement" / "v1"
    ctx = load(case, outputs)
    notes, resolved, note_paths = load_notes(outputs, case, notes_run, variants)
    llm = LLM(out / "requests.jsonl", generate)
    sg_cache = sg_dir / "requests.jsonl"
    own_keys, sg_keys = set(llm.cache), set()
    for line in open(sg_cache):                          # read-only reuse of unchanged signatures
        r = json.loads(line)
        sg_keys.add(r["key"])
        llm.cache.setdefault(r["key"], r)
    al = Aligner(ctx, llm, notes)
    sg = {s["start"]: s for s in json.load(open(sg_dir / "refined_groupings.json"))["starts"]}
    sg_sig_keys = {s["key"] for s in json.load(open(sg_dir / "signatures.json"))["signatures"]}
    configs = []
    for start in STARTS:
        groups = [g["clips"] for g in sg[start]["refined"]["groups"]]
        for v in variants:
            print(f"{case} {start} + {v}: {len(groups)} groups", flush=True)
            configs.append(al.configure(start, groups, v))
            configs.append(al.fixed(configs[-1]))
    write_json({"case": case, "score_map": AL.SCORE, "variants": {v: {k[1]: r for k, r in al.compat_cache.items()
                                                                       if k[0] == v} for v in variants}},
               out / "compatibility.json")
    write_json({"case": case, "parameters": params(), "configs": [
        {k: c[k] for k in ("id", "start", "notes")} | {"initial": c["initial"]["alignment"], "final": c["final"]["alignment"]}
        for c in configs]}, out / "alignments.json")
    write_json({"case": case, "configs": [{k: c[k] for k in ("id", "start", "notes")} | c["refinement"] for c in configs
                                          if "derived_from" not in c]},
               out / "refinements.json")
    write_json({"case": case, "time_axis": "processed (V-JEPA) seconds unless prefixed recording_", "configs": [
        {k: c[k] for k in ("id", "start", "notes")} | {"initial": c["initial"]["segmentation"],
                                                         "final": c["final"]["segmentation"]} for c in configs]},
               out / "final_segmentation.json")
    write_json({"case": case, "signatures": [s for k, s in al.A.sigs.items() if k not in sg_sig_keys]},
               out / "signatures.json")
    from .report import write_report
    write_report(case, configs, al, notes, resolved, out)
    used = {r for r in [c.get("request") for c in al.compat_cache.values()] if r}
    used |= {x["request"] for c in configs for x in c["refinement"]["merge_review"] + c["refinement"]["split_review"]}
    used |= {s["request"] for s in al.A.sigs.values() if s.get("request")}      # incl. reused signatures
    reqs = [llm.cache[k] for k in used if k in llm.cache]
    manifest = {
        "case": case, "run": run_name, "git_revision": git_revision(Path(__file__).resolve().parent),
        "inputs": {str(p): sha256(p) for p in [*ctx["paths"].values(), *note_paths.values(), sg_dir / "refined_groupings.json",
                                                sg_dir / "signatures.json", sg_cache]},
        "prompts": {n: sha256(PROMPTS / f"{n}.md") for n in ("compat_v1", "merge_v1", "split_v1")},
        "model": llm.meta or "all responses from cache (model not loaded in this run)",
        "parameters": params(), "notes_run": notes_run, "variants": list(variants), "step_ab_resolutions": resolved,
        "stats": {"requests_used": len(reqs), "from_semantic_refinement_cache": len(used & (sg_keys - own_keys)),
                  "generated_this_run": len(set(llm.cache) - own_keys - sg_keys),
                  "generate_s": round(sum(r.get("generate_s", 0) for r in reqs), 1),
                  "input_tokens": sum(r.get("input_tokens", 0) for r in reqs),
                  "output_tokens": sum(r.get("output_tokens", 0) for r in reqs),
                  "max_input_tokens": max((r.get("input_tokens", 0) for r in reqs), default=None),
                  "truncated": sum(bool(r.get("hit_max_tokens")) for r in reqs),
                  "invalid_compat": sum(not c["valid"] for c in al.compat_cache.values())},
        "not_read": ["ground truth", "evaluation outputs", "images or video", "expert_verification.json (layer B)"],
        "frozen_predictions": {f: sha256(out / f) for f in FROZEN}}
    write_json(manifest, out / "manifest.json")
    print(json.dumps(manifest["stats"]), flush=True)
    return configs


def params():
    return {"score_map": AL.SCORE, "null_score": AL.NULL_SCORE, "skip_cost": AL.SKIP_COST, "back_cost": AL.BACK_COST,
            "ambiguity_margin": AL.AMBIGUITY, "refinement_rounds": 1,
            "merge_rule": "nominated by shared step (or unmatched + partial); continuation, moderate/strong evidence, "
                          "semantic basis, cited frames on both sides",
            "split_rule": ">=2 steps rated >= partial nominate; decision split at a clip edge, moderate/strong evidence, "
                          "semantic basis, cited frames before and after the edge",
            "fixed_before_evaluation": True}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v1")
    p.add_argument("--notes-run", default="v1", help="note_steps run whose steps_reviewed.json is the original variant")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    a = p.parse_args()
    run(a.case, a.outputs, a.run, notes_run=a.notes_run, variants=tuple(a.variants))


if __name__ == "__main__":
    main()
