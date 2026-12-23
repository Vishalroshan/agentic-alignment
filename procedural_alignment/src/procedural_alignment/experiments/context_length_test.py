"""V3 global-context experiment: does chronological context change Qwen's step assignments?

    python -m procedural_alignment.experiments.context_length_test --case case_a --measure    # prompt lengths only (tokenizer, no GPU)
    python -m procedural_alignment.experiments.context_length_test --case case_a              # run, freeze, then compare

The 23 dp:vjepa+dino groups of semantic_refinement v1 stay fixed (no merges or splits). Each target group (the V3 pilot
window G13-G19) is assigned once with local context (its own evidence + the 13 steps) and once with global context
(the same + a chronological overview of all groups, the frames on either side of every group boundary and the measured
change at each boundary). One prompt template (context_test_group_assignment) and schema for both. Every context line is copied from the
V2 observation cache or the boundary measurements; nothing is inferred. Inputs exclude previous predicted labels, Opus
predictions and annotations. Predictions are hashed into manifest.json before the comparison step reads the V3 pilot.
"""
import argparse
import json
import re
import statistics as st
import time
from collections import Counter
from pathlib import Path

from alignment_common.timeline import write_json
from alignment_reasoning.evidence import claims_of

from .. import staged_rules as R
from ..notes import load_original
from ..staged_reasoning import V3, fill, sha, template, PROMPTS

TARGETS = range(13, 20)            # 1-based group numbers: the V3 pilot window
BUDGET = 15000                     # complete prompt tokens; largest verified on this GPU: 15,825 (14.0 GB peak)
FIELDS = ("tissue", "openings")    # frame fields copied into boundary lines (instrument: overview counts + actions)
FIELD_WORDS = 12                   # each copied field cut to its first words (keeps G19's global prompt in budget)
TASK = "context_test_group_assignment"


def frame_fields(text, fields=FIELDS):
    """The named fields of a frame line, verbatim (a substring selection, no rewording)."""
    bits = re.split(r"(?:^|; )(tissue|openings|instrument|blood|visibility|change from previous): ", text)
    parts = dict(zip(bits[1::2], bits[2::2]))
    cut = lambda t: " ".join(t.split()[:FIELD_WORDS]) + (" …" if len(t.split()) > FIELD_WORDS else "")
    return "; ".join(f"{f}: {cut(parts[f])}" for f in fields if f in parts)


class Context:
    def __init__(self, v, ctx, groups):
        self.v, self.ctx, self.groups = v, ctx, groups
        self.store = {c["clip_id"]: R.clip_store(ctx, c["clip_id"]) for c in ctx["clips"]}
        self.total = ctx["clips"][-1]["end_s"]

    def span(self, g):
        a, b = self.ctx["clips"][self.ctx["pos"][g[0]]], self.ctx["clips"][self.ctx["pos"][g[-1]]]
        return a["start_s"], b["end_s"]

    def evidence(self, g):
        """Every labelled line of every clip of the group, untruncated (V3 clip views)."""
        return "\n".join(R.render_clip(self.store[c])[0] for c in g)

    def frame(self, cid, which):
        fr = [k for k, l in self.store[cid]["lines"].items() if l["kind"] == "frame"]
        return (fr[0] if which == "first" else fr[-1]) if fr else None

    def overview_line(self, i, target):
        g = self.groups[i]
        a, b = self.span(g)
        nf = sum(self.store[c]["n_frames"] for c in g)
        ni = sum(self.store[c]["n_instrument"] for c in g)
        acts = Counter(x["text"] + (" (weak)" if x["weak"] else "") for c in g if self.ctx["obs"].get(c)
                       for x in claims_of(self.ctx["obs"][c]) if x["kind"] == "action")
        act = ", ".join(f"{k} x{n}" if n > 1 else k for k, n in acts.most_common()) or "none recorded"
        return (f"G{i + 1:02d}{'  <- TARGET' if i == target else ''} | {a:.0f}-{b:.0f} s | {len(g)} clips | "
                f"instrument in {ni}/{nf} frames | actions: {act}")

    def boundary_line(self, i):
        left, right = self.groups[i], self.groups[i + 1]
        lf, rf = self.frame(left[-1], "last"), self.frame(right[0], "first")
        show = lambda lab: f"{lab}: {frame_fields(self.store[lab.split('.')[0]]['lines'][lab]['text'])}" if lab else "no observations"
        n = R.edge_numbers(self.ctx["edges"][self.ctx["pos"][left[-1]]])
        pc = lambda x: "n/a" if x["value"] is None else f"{x['value']:.0%}" + ("" if x["reliability"] == "ok" else " unreliable")
        nums = f"motion {pc(n['motion'])}, appearance {pc(n['appearance'])}"
        return f"G{i + 1:02d}|G{i + 2:02d} ({nums})\n  before: {show(lf)}\n  after: {show(rf)}"

    def context_block(self, target):
        lines = [f"\nCHRONOLOGICAL CONTEXT (context only; assign only the TARGET segment). The whole video, "
                 f"{self.total:.0f} s, as {len(self.groups)} segments in time order (time, clips, frames with an "
                 f"instrument visible, action words recorded by the describer):"]
        lines += [self.overview_line(i, target) for i in range(len(self.groups))]
        lines += ["", "At each segment boundary: the measured motion-feature and anatomy-appearance change (support "
                      "only), and the last frame before and the first frame after the boundary (tissue and openings "
                      f"fields copied from the observations, each cut after {FIELD_WORDS} words):"]
        lines += [self.boundary_line(i) for i in range(len(self.groups) - 1)]
        return "\n".join(lines) + "\n"

    def prompt(self, target, arm):
        g = self.groups[target]
        a, b = self.span(g)
        tpl, schema = self.v.tpl[TASK]
        return fill(tpl, RULES=self.v.rules, STEPS=self.v.steps_text, CONTEXT=self.context_block(target) if arm == "global" else "",
                    DURATION=f"{b - a:.1f}", N_CLIPS=len(g), EVIDENCE=self.evidence(g),
                    SCHEMA=json.dumps(schema, separators=(",", ":")))


def count_tokens(prompts):
    """Complete prompt length as the runner builds it (chat template, thinking off), tokenizer only."""
    from transformers import AutoTokenizer
    from qwen_descriptions.infer import MODELS, model_path
    tok = AutoTokenizer.from_pretrained(model_path(MODELS["qwen35"])[0])
    text = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                             enable_thinking=False, tokenize=False)
    return {k: len(tok(text(p), add_special_tokens=False)["input_ids"]) for k, p in prompts.items()}


def step_of(x, K):
    """A step number 1..K, 'unmatched', or None (invalid)."""
    if isinstance(x, str) and x.strip().lower() == "unmatched":
        return "unmatched"
    try:
        n = int(re.sub(r"^step\s*", "", str(x).strip(), flags=re.I))
    except ValueError:
        return None
    return n if 1 <= n <= K else None


def check(obj, prompt, C, target, K):
    labs = {k: l for s in C.store.values() for k, l in s["lines"].items()}
    own = set(C.groups[target])
    cite = lambda c: {**R.check_citation([c.get("label")], c.get("quote", ""), labs, prompt), "label": c.get("label"),
                      "in_target": str(c.get("label", "")).split(".")[0] in own}
    return {"step": step_of(obj["step"], K), "raw_step": obj["step"],
            "alternatives": [s for s in (step_of(x, K) for x in obj["alternatives"]) if s is not None],
            "support": [cite(c) for c in obj["support"]], "contradict": [cite(c) for c in obj["contradict"]],
            "missing": obj["missing"], "relies_on_order": obj["relies_on_order"],
            "context_resolves": obj["context_resolves"], "confidence": obj["confidence"]}


# ---------------------------------------------------------------- comparison (after freezing)
def compare(out, pilot, groups, K, total, ctx):
    P = json.load(open(out / "state" / "assignments.json"))
    D = json.load(open(pilot / "state" / "S7_decode.json"))
    lab = lambda g: "unmatched" if g["step"] is None else g["step"]
    soft = {g["segment"]: g for g in (D["after_audit"] or D["final"])["soft_order"]["groups"]}
    vis = {g["segment"]: g for g in D["final"]["visual_only"]["groups"]}
    mids = {f"G{i + 1:02d}": ((ctx["clips"][ctx["pos"][g[0]]]["start_s"] + ctx["clips"][ctx["pos"][g[-1]]]["end_s"]) / 2 / total)
            for i, g in enumerate(groups)}
    rows = []
    for name in [f"G{t:02d}" for t in TARGETS]:
        a, b = P["assignments"][name]["local"], P["assignments"][name]["global"]
        rows.append({"segment": name, "order_only": R.prior_step(mids[name], K), "v3_pilot_soft": lab(soft[name]),
                     "v3_pilot_visual_only": lab(vis[name]), "local": a.get("step"), "global": b.get("step"),
                     "v3_pilot_soft_decided_by": soft[name]["decided_by"], "v3_pilot_visual_decided_by": vis[name]["decided_by"],
                     "local_alternatives": a.get("alternatives"), "global_alternatives": b.get("alternatives"),
                     "local_conf": a.get("confidence"), "global_conf": b.get("confidence"),
                     "local_order": a.get("relies_on_order"), "global_order": b.get("relies_on_order"),
                     "local_context": a.get("context_resolves"), "global_context": b.get("context_resolves")})
    agree = lambda x, y: sum(1 for r in rows if r[x] == r[y])
    keys = ("local", "global", "order_only", "v3_pilot_soft", "v3_pilot_visual_only")
    return {"rows": rows, "agreement": {f"{x} = {y}": f"{agree(x, y)}/{len(rows)}" for i, x in enumerate(keys) for y in keys[i + 1:]}}


def arm_stats(P, arm, log_by_key):
    A = [x[arm] for x in P["assignments"].values()]
    ok = [a for a in A if a.get("valid")]
    cites = [c for a in ok for c in a["support"]]
    recs = [log_by_key[a["request"]] for a in A]
    att = [t for r in recs for t in r["attempts"]]
    tot = lambda f: sum(t.get(f) or 0 for t in att)
    return {"valid": f"{len(ok)}/{len(A)}", "valid_step": sum(a["step"] is not None for a in ok),
            "first_try": sum(not r["attempts"][0]["fatal"] for r in recs), "retries": len(att) - len(recs),
            "unmatched": sum(a["step"] == "unmatched" for a in ok),
            "confidence": dict(Counter(a["confidence"] for a in ok)),
            "relies_on_order": sum(bool(a["relies_on_order"]) for a in ok),
            "context_resolves": dict(Counter(a["context_resolves"] for a in ok)),
            "alternatives_mean": round(st.mean(len(a["alternatives"]) for a in ok), 2) if ok else None,
            "support_cites": len(cites), "support_counted": sum(R.cited(c) for c in cites),
            "support_match": dict(Counter(c["match"] for c in cites)),
            "support_from_target": sum(c["in_target"] for c in cites),
            "support_weak_line": sum(c["grade"] == "weak" for c in cites if R.cited(c)),
            "contradict_cites": sum(len(a["contradict"]) for a in ok),
            "input_tokens": [t.get("input_tokens") for t in att], "output_tokens_mean": round(tot("output_tokens") / max(1, len(att)), 1),
            "generate_s_total": round(tot("generate_s"), 1), "generate_s_mean": round(tot("generate_s") / max(1, len(att)), 1),
            "peak_vram_gb_max": max((t.get("peak_vram_gb") or 0) for t in att), "truncated": sum(bool(t.get("hit_max_tokens")) for t in att)}


def write_report(out, P, M, Cmp, man):
    L = ["# V3 global-context experiment (case_a, 23 fixed groups, targets G13-G19)", "",
         "Local = target evidence + 13 steps; global = the same + chronological overview, boundary frames and measured "
         "boundary change. Same template and schema. Predictions hashed in manifest.json before the comparison was "
         "computed. No annotations, evaluation outputs, Opus predictions or previous labels were inputs.", "",
         "## Prompt lengths (complete prompt, tokens)", "| segment | local | global | budget |", "|---|---|---|---|"]
    L += [f"| {g} | {x['local']} | {x['global']} | {BUDGET} |" for g, x in P["prompt_tokens"].items()]
    L += ["", "## Per arm", "| metric | local | global |", "|---|---|---|"]
    for k in M["local"]:
        if k != "input_tokens":
            L.append(f"| {k} | {M['local'][k]} | {M['global'][k]} |")
    L += ["", "## Assignments", "| segment | order-only | V3 pilot (soft order) | V3 pilot (visual only) | local | global | "
          "local alt | global alt | conf local/global | relies on order local/global | context resolves (global) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in Cmp["rows"]:
        star = lambda k: "" if r[f"{k}_decided_by"] == "visual" else "*"
        L.append(f"| {r['segment']} | {r['order_only']} | {r['v3_pilot_soft']}{star('v3_pilot_soft')} | "
                 f"{r['v3_pilot_visual_only']}{star('v3_pilot_visual')} | {r['local']} | "
                 f"{r['global']} | {r['local_alternatives']} | {r['global_alternatives']} | {r['local_conf']}/{r['global_conf']} | "
                 f"{r['local_order']}/{r['global_order']} | {r['global_context']} |")
    L += ["", "`*` = the pilot label was not decided by visual evidence (order tiebreak among tied steps, or order override).",
          "", "Agreement: " + "; ".join(f"{k} {v}" for k, v in Cmp["agreement"].items()), "",
          "## Per assignment (support citations: label, match, target/context)", ""]
    for g, x in P["assignments"].items():
        for arm in ("local", "global"):
            a = x[arm]
            if not a.get("valid"):
                L.append(f"- {g} {arm}: invalid reply")
                continue
            cs = ", ".join(f"{c['label']} {c['match']}{'' if c['in_target'] else ' (context)'}" for c in a["support"])
            L.append(f"- {g} {arm}: step {a['step']} (alt {a['alternatives']}, {a['confidence']}); support: {cs or 'none'}; "
                     f"contradict {len(a['contradict'])}; missing: {'; '.join(a['missing'])[:200]}")
    L += ["", f"Wall time {man['wall_s']} s."]
    (out / "report.md").write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="context_length_test")
    p.add_argument("--pilot", default="v3_pilot")
    p.add_argument("--measure", action="store_true", help="count prompt tokens and stop")
    a = p.parse_args()
    t0 = time.time()
    base = Path(a.outputs) / a.case / "procedural_alignment"
    out = base / a.run
    if out.exists() and not a.measure and (out / "manifest.json").exists():
        raise SystemExit(f"{out} is frozen (manifest.json exists); use a new --run")
    v = V3(a.case, a.outputs, a.run, (TARGETS[0], TARGETS[-1]), "v2", out_dir=out)
    v.tpl[TASK] = template(TASK)
    steps = load_original(a.outputs, a.case, "v2")
    v.steps_text = "\n\n".join(steps[i]["text"] for i in sorted(steps))
    sg = json.load(open(Path(a.outputs) / a.case / "semantic_refinement" / "v1" / "refined_groupings.json"))
    groups = [g["clips"] for g in next(s for s in sg["starts"] if s["start"] == "dp:vjepa+dino")["refined"]["groups"]]
    assert len(groups) == 23 and len(steps) == v.K == 13
    C = Context(v, v.ctx, groups)
    prompts = {(f"G{t:02d}", arm): C.prompt(t - 1, arm) for t in TARGETS for arm in ("local", "global")}
    ntok = count_tokens({f"{g}|{arm}": q for (g, arm), q in prompts.items()})
    tokens = {g: {arm: ntok[f"{g}|{arm}"] for arm in ("local", "global")} for g in dict.fromkeys(g for g, _ in prompts)}
    print(json.dumps(tokens), flush=True)
    over = {k: n for k, n in ntok.items() if n > BUDGET}
    if a.measure or over:
        if over:
            raise SystemExit(f"over the {BUDGET}-token budget: {over}")
        return

    assignments = {}
    for (g, arm), q in prompts.items():
        obj, rec = v.ask(TASK, q, f"assign_{arm}")
        r = {"request": rec["attempts"][-1]["key"], "valid": obj is not None}
        if obj is not None:
            r.update(check(obj, rec["prompt"], C, int(g[1:]) - 1, v.K))
            r["valid"] = r["step"] is not None
        assignments.setdefault(g, {})[arm] = r
        print(g, arm, r.get("step"), r.get("confidence"), flush=True)

    # ---- freeze before any comparison
    st_dir = out / "state"
    write_json({"targets": list(assignments), "prompt_tokens": tokens, "assignments": assignments}, st_dir / "assignments.json")
    write_json([{k: x[k] for k in ("task", "kind", "attempts", "valid")} for x in v.log], st_dir / "request_log.json")
    man = {"case": a.case, "run": a.run, "groups": "semantic_refinement v1 dp:vjepa+dino refined (23, fixed)",
           "targets": list(assignments), "budget_tokens": BUDGET, "inputs": v.inputs | {"steps": "notes.load_original v2"},
           "prompts": {n: sha(PROMPTS / f"{n}.md") for n in ("staged_rules", TASK)},
           "model": v.llm.meta or "all responses from cache (model not loaded in this run)",
           "not_inputs": ["previous predicted labels", "Opus/Claude predictions", "annotations", "evaluation outputs"],
           "wall_s": round(time.time() - t0, 1),
           "frozen_sha256": {q.name: sha(q) for q in sorted(st_dir.glob("*.json"))} | {"requests.jsonl": sha(out / "requests.jsonl")}}
    write_json(man, out / "manifest.json")

    # ---- comparison (reads the V3 pilot's decoded labels only now)
    P = json.load(open(st_dir / "assignments.json"))
    log_by_key = {x["attempts"][-1]["key"]: x for x in v.log}
    M = {arm: arm_stats(P, arm, log_by_key) for arm in ("local", "global")}
    Cmp = compare(out, base / a.pilot, groups, v.K, C.total, v.ctx)
    write_json({"arms": M, "comparison": Cmp}, out / "comparison.json")
    write_report(out, P, M, Cmp, man)
    print(json.dumps(M, indent=1), json.dumps(Cmp["agreement"]), sep="\n")


if __name__ == "__main__":
    main()
