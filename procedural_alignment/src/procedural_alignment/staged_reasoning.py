"""V3: staged micro-tasks with a deterministic decoder (Architecture A of qwen_orchestration_plan.md). Qwen3.5-9B
(INT8, greedy, thinking off), text only, the same V2 evidence as v1/v2 (semantic_refinement.evidence.load).

    python -m procedural_alignment.staged_reasoning --case case_a --groups 13-19 --run v3_pilot     # vlm_qwen35 env

Stages (state files in outputs/<case>/procedural_alignment/<run>/state/):
  S2 clip events, S3 claim challenge               note-blind clip-level evidence verification
  S4 edge screen, S4b edge challenge, S5 refinement note-blind boundary screening of every edge, one round
  S6 pairwise step comparison                       order-blind, both presentation orders
  S7 decoding                                       flexible (lambda 0 / 0.5) and order-only baseline; fixed if possible
  S8 audit                                          deterministic ambiguity/consistency flags; untested labels re-checked
Every request is cached by prompt hash (requests.jsonl). No annotations, evaluation outputs, Opus predictions,
images or video are read.
"""
import argparse
import hashlib
import json
import re
import statistics as st
import time
from pathlib import Path

import semantic_refinement.run as SG
from alignment_common.timeline import write_json
from semantic_refinement.evidence import load

from . import staged_rules as R

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
TASKS = ("staged_clip_events", "staged_claim_challenge", "staged_edge_screen", "staged_edge_challenge", "staged_pairwise_comparison")
MAX_NEW_TOKENS = 700      # measured decode ~3 tokens/s: caps a runaway reply at ~4 min (v1/v2 used 1536)
MAX_EVENTS_CHARS = 6000   # S6 segment events budget (~1.5k tokens); higher-grade events first
MAX_LINES = 12            # S6 selected raw lines
MODIFICATIONS = [
    "S1 step profiler not run: deterministic lexicon profiles with anatomy masking (plan ablation A9 path).",
    "One user message per request (runner has no system role): the shared rules open every prompt.",
    "Quotes capped at 12 words (plan: 25): generation measured at ~3 tokens/s.",
    "No grammar-constrained decoding (transformers runner): parse, validate against the schema, retry once.",
    "Schema errors 'unexpected key' and 'over-long string' are soft (recorded, object used); others fatal.",
    "Near-verbatim quotes (>= 80% of words) are accepted and counted separately from exact quotes.",
    "Evidence read from the structured observation cache, untruncated (no compaction; no junction-text merge needed).",
    "S4 views show the last/first 3 frames plus persistent-structure and uncertainty lines of each clip.",
    "Changes (merge/split) need confidence != low and a standing S4b challenge.",
    "SP4 revised (after the pilot): a split may bound a segment without its own intervention event only if every "
    "split bounding it is a verified, sustained change of target or activity (S4 verdict target_change, "
    "activity_type_change or completion_then_new_target, confidence != low, a valid citation on each side, S4b "
    "stands) and the segment spans >= 2 clips; otherwise the adjacent split with the lower appearance change is "
    "dropped. Unmatched note steps never create or keep a split.",
    "Merges and splits of one round are applied together (v1 blocked merges next to split groups).",
    "Pilot: a window of groups; decoding starts free (any previous step), fixed decoding skipped when the window has "
    "fewer segments than steps; audit re-checks capped at 3.",
    "S8 audit is deterministic (staged_rules.audit_checks) instead of the LLM audit (plan 6.7, retired after the pilot): "
    "flags only, and an untested decoded step is the only re-check trigger; re-checks reuse every pair already judged.",
    "S6 evidence shows each event with the single line its quote was matched to; a quote copied from another printed "
    "line than the one cited is 'wrong_label' and does not count.",
    "S6 reply format: one-line JSON with keys in a fixed order ending in winner (the pilot's 15 retries were replies "
    "that stopped before winner).",
]


def template(name):
    t = (PROMPTS / f"{name}.md").read_text()
    return re.search(r"```text\n(.*?)\n```", t, re.S).group(1), json.loads(re.search(r"```json\n(.*?)\n```", t, re.S).group(1))


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else Path(x).read_bytes()).hexdigest()


def fill(tpl, **kw):
    for k, v in kw.items():
        tpl = tpl.replace("{{" + k + "}}", str(v))
    assert "{{" not in tpl, re.findall(r"\{\{\w+\}\}", tpl)
    return tpl


class V3:
    def __init__(self, case, outputs, run, groups_range, notes_run, max_rechecks=3, out_dir=None, generate=None):
        self.case, self.out = case, Path(out_dir or Path(outputs) / case / "procedural_alignment" / run)
        (self.out / "state").mkdir(parents=True, exist_ok=True)
        self.ctx = load(case, outputs)
        sg = Path(outputs) / case / "semantic_refinement" / "v1" / "refined_groupings.json"
        start = next(s for s in json.load(open(sg))["starts"] if s["start"] == "dp:vjepa+dino")
        allg = [g["clips"] for g in start["refined"]["groups"]]
        a, b = groups_range
        self.gnames = [f"G{i:02d}" for i in range(a, b + 1)]
        self.groups = allg[a - 1:b]
        self.group_of = {c: n for n, g in zip(self.gnames, self.groups) for c in g}
        self.clips = [{"clip_id": c, "pos": self.ctx["pos"][c]} for g in self.groups for c in g]
        self.total_s = self.ctx["clips"][-1]["end_s"]
        steps_path = Path(outputs) / case / "note_steps" / notes_run / "steps_reviewed.json"
        self.steps = json.load(open(steps_path))["steps"]
        self.K = len(self.steps)
        self.prof = R.profiles(self.steps)
        self.rules = re.search(r"```text\n(.*?)\n```", (PROMPTS / "staged_rules.md").read_text(), re.S).group(1)
        self.tpl = {t: template(t) for t in TASKS}
        self.store = {c["clip_id"]: R.clip_store(self.ctx, c["clip_id"]) for c in self.clips}
        SG.MAX_NEW_TOKENS = MAX_NEW_TOKENS     # read by SG.qwen() at generation time
        self.llm = SG.LLM(self.out / "requests.jsonl", generate)
        self.log, self.max_rechecks = [], max_rechecks
        self.inputs = {str(p): sha(p) for p in [*self.ctx["paths"].values(), sg, steps_path]}

    # ------------------------------------------------------------ model call with schema validation and one retry
    def ask(self, task, prompt, kind):
        schema = self.tpl[task][1]
        rec = {"task": task, "kind": kind, "attempts": []}
        p = prompt
        for attempt in (1, 2):
            obj, how, r = self.llm(p, kind)
            errs = R.schema_errors(obj, schema) if obj is not None else [("fatal", "no JSON object")]
            fatal = [e for s, e in errs if s == "fatal"]
            rec["attempts"].append({"key": r["key"], "json": how, "fatal": fatal, "soft": [e for s, e in errs if s == "soft"],
                                    "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
                                    "generate_s": r.get("generate_s"), "peak_vram_gb": r.get("peak_vram_gb"),
                                    "hit_max_tokens": r.get("hit_max_tokens"), "error": r.get("error")})
            if not fatal:
                rec["valid"], rec["prompt"] = True, p
                self.log.append(rec)
                return obj, rec
            p = (prompt + "\n\nYOUR PREVIOUS REPLY WAS INVALID: " + "; ".join(fatal[:5])
                 + ". Reply again with one JSON object that matches the schema exactly.")
        rec["valid"], rec["prompt"] = False, prompt
        self.log.append(rec)
        return None, rec

    # ------------------------------------------------------------ S2 + S3: clip-level evidence verification
    def context_line(self, pos, which):
        if not 0 <= pos < len(self.ctx["clips"]):
            return f"({which}: none)"
        cid = self.ctx["clips"][pos]["clip_id"]
        st_ = self.store.get(cid) or R.clip_store(self.ctx, cid)
        fr = [k for k, l in st_["lines"].items() if l["kind"] == "frame"]
        if not fr:
            return f"({which}: no observations)"
        k = fr[-1] if which == "previous clip, last frame" else fr[0]
        return f"{which}: {cid} frame {k.split('.')[1]}: {st_['lines'][k]['text']}"

    def clip_events(self, cid):
        s, pos = self.store[cid], self.ctx["pos"][cid]
        view, _ = R.render_clip(s)
        tpl, schema = self.tpl["staged_clip_events"]
        prompt = fill(tpl, RULES=self.rules, EVENT_VOCABULARY=", ".join(R.EVENTS),
                      PREV=self.context_line(pos - 1, "previous clip, last frame"),
                      NEXT=self.context_line(pos + 1, "next clip, first frame"), CLIP=view,
                      SCHEMA=json.dumps(schema, separators=(",", ":")))
        obj, rec = self.ask("staged_clip_events", prompt, "clip_events")
        out = {"clip": cid, "request": rec["attempts"][-1]["key"], "valid": rec["valid"], "events": [], "notes": []}
        inst = "absent_all" if s["n_instrument"] == 0 else "present_all" if s["n_instrument"] == s["n_frames"] else "present_some"
        out["instrument_state"] = inst
        if obj is None:
            return out
        if obj.get("instrument_state") != inst:
            out["notes"].append(f"V6: instrument_state {obj.get('instrument_state')} -> {inst}")
        for i, e in enumerate(obj.get("events", [])):
            c = R.check_citation(e.get("labels"), e.get("quote", ""), s["lines"], prompt)
            out["events"].append({"index": i, "clip": cid, "type": e.get("type"), "labels": e.get("labels"),
                                  "quote": e.get("quote"), "model_basis": e.get("basis"),
                                  "target_descriptor": e.get("target_descriptor", ""), **c,
                                  "status": "unchallenged" if R.cited(c) else "invalid_citation"})
        out["episode"], out["caveats"] = obj.get("episode"), obj.get("caveats")
        return out

    def challenge_claims(self, ce):
        s = self.store[ce["clip"]]
        mods = [e for e in ce["events"] if e["type"] in R.MOD and e["status"] == "unchallenged"]
        for e in mods:
            if e["grade"] not in R.SUPPORT:
                e["status"] = "weak_only"
        todo = [e for e in mods if e["status"] == "unchallenged"]
        if not todo:
            return None
        view, _ = R.render_clip(s)
        tpl, schema = self.tpl["staged_claim_challenge"]
        listing = "\n".join(json.dumps({"event_index": n, "type": e["type"], "labels": e["labels"], "quote": e["quote"]})
                            for n, e in enumerate(todo))
        prompt = fill(tpl, RULES=self.rules, CLIP=view, EVENTS=listing, SCHEMA=json.dumps(schema, separators=(",", ":")))
        obj, rec = self.ask("staged_claim_challenge", prompt, "claim_challenge")
        ce["challenge_request"] = rec["attempts"][-1]["key"]
        got = {v["event_index"]: v for v in (obj or {}).get("verdicts", []) if isinstance(v.get("event_index"), int)}
        for n, e in enumerate(todo):
            v = got.get(n)
            if v is None:                                   # challenger silent or invalid: treat as downgraded
                e["status"], e["challenge"] = "downgraded", {"reason": "no verdict returned"}
            else:
                e["status"], e["challenge"] = v["status"], v
            if e["status"] == "downgraded" and R.RANK[e["grade"]] > R.RANK["apparent"]:
                e["grade"] = "apparent"
        return rec

    def verified(self, cid):
        """Events that can carry decisions: valid citation, support grade, not rejected or weak-only."""
        return [e for e in self.S2[cid]["events"]
                if e["status"] in ("unchallenged", "upheld", "downgraded") and e["grade"] in R.SUPPORT
                and e["type"] in R.EVENTS]

    def events_text(self, cid, limit=None):
        ev = sorted(self.verified(cid), key=lambda e: (e["type"] not in R.MOD, -R.RANK[e["grade"]]))
        parts = [f"{e['type']} [{', '.join(e['labels_valid'])}] \"{e['quote']}\" ({e['grade']}, {e['status']})" for e in ev]
        return "; ".join(parts[:limit]) if parts else "none"

    # ------------------------------------------------------------ S4 + S4b + S5: note-blind boundaries
    def edge_view(self, left, right):
        keep = ("persistent_structures", "uncertainty")
        lv, _ = R.render_clip(self.store[left], ("last", R.EDGE_FRAMES), keep)
        rv, _ = R.render_clip(self.store[right], ("first", R.EDGE_FRAMES), keep)
        return lv, rv

    def screen_edge(self, i):
        left, right = self.clips[i]["clip_id"], self.clips[i + 1]["clip_id"]
        e = self.clips[i]["pos"]
        kind = "junction" if self.group_of[left] != self.group_of[right] else "internal"
        nums = R.edge_numbers(self.ctx["edges"][e])
        lv, rv = self.edge_view(left, right)
        tpl, schema = self.tpl["staged_edge_screen"]
        prompt = fill(tpl, RULES=self.rules, EDGE=e, LEFT_ID=left, LEFT=lv, LEFT_EVENTS=self.events_text(left),
                      RIGHT_ID=right, RIGHT=rv, RIGHT_EVENTS=self.events_text(right), NUMBERS=R.numbers_text(nums),
                      SCHEMA=json.dumps(schema, separators=(",", ":")))
        obj, rec = self.ask("staged_edge_screen", prompt, "edge_screen")
        sl, sr = self.store[left], self.store[right]
        lf = [l for l in sl["lines"].values() if l["kind"] == "frame"][-R.EDGE_FRAMES:]
        rf = [l for l in sr["lines"].values() if l["kind"] == "frame"][:R.EDGE_FRAMES]
        facts = {"left_shown_instr": any(l["instrument"] for l in lf), "right_shown_instr": any(l["instrument"] for l in rf),
                 "left_absent_all": sl["n_instrument"] == 0, "right_absent_all": sr["n_instrument"] == 0,
                 "left_has_mod": any(x["type"] in R.MOD for x in self.verified(left)),
                 "right_has_mod": any(x["type"] in R.MOD for x in self.verified(right)),
                 "eligible": sl["n_instrument"] + sr["n_instrument"] > 0}
        lines = {**sl["lines"], **sr["lines"]}
        ev, note = [], None
        if obj:
            for x in obj["evidence"]:
                side_lines = sl["lines"] if x["side"] == "left" else sr["lines"]
                ev.append({**x, **R.check_citation([x["label"]], x["quote"], side_lines, prompt)})
            v, note = R.v6_check(obj, facts)
            obj = {**obj, "verdict": v}
        prop = R.propose_edge(kind, obj, ev, nums, facts)
        return {"edge": e, "between": [left, right], "kind": kind, "groups": [self.group_of[left], self.group_of[right]],
                "numbers": nums, "facts": facts, "screen": obj, "citations": ev, "v6_note": note, "proposal": prop,
                "request": rec["attempts"][-1]["key"], "valid": rec["valid"], "_prompt_view": (lv, rv), "_lines": lines}

    def challenge_edge(self, r):
        lv, rv = r["_prompt_view"]
        nums = r["numbers"]
        view = (f"BEFORE THE CUT (end of {r['between'][0]}):\n{lv}\nVerified events: {self.events_text(r['between'][0])}\n\n"
                f"AFTER THE CUT (start of {r['between'][1]}):\n{rv}\nVerified events: {self.events_text(r['between'][1])}\n\n"
                f"CHANGE MEASUREMENTS AT THE CUT (support only):\n{R.numbers_text(nums)}")
        tpl, schema = self.tpl["staged_edge_challenge"]
        prompt = fill(tpl, RULES=self.rules, VERDICT=r["screen"]["verdict"], EDGE_VIEW=view,
                      SCREEN=json.dumps({k: r["screen"][k] for k in ("verdict", "evidence", "same_target", "confidence")}),
                      SCHEMA=json.dumps(schema, separators=(",", ":")))
        obj, rec = self.ask("staged_edge_challenge", prompt, "edge_challenge")
        cites = [R.check_citation([x["label"]], x["quote"], r["_lines"], prompt) for x in (obj or {}).get("counter_evidence", [])]
        r["challenge"] = {"response": obj, "citations": cites, "request": rec["attempts"][-1]["key"], "valid": rec["valid"]}
        r["applied"] = bool(obj and obj["stands"])
        if not r["applied"]:
            r["not_applied_because"] = "challenge invalid" if obj is None else "challenge: conclusion does not stand"

    def refine(self):
        start = {c["pos"] for g in self.groups[:-1] for c in self.clips if c["clip_id"] == g[-1]}
        merges = {r["edge"] for r in self.S4 if r["proposal"]["action"] == "merge" and r.get("applied")}
        splits = {r["edge"] for r in self.S4 if r["proposal"]["action"] == "split" and r.get("applied")}
        dropped = []
        boring = {"contact_only", "no_instrument_view", "view_change", "bleeding_change", "instrument_exchange", "withdrawal"}
        while True:                                     # SP4 (revised): see MODIFICATIONS
            segs = R.segments_from(self.clips, (start - merges) | splits)
            bad = None
            for s in segs:
                adj = [x for x in splits if x in (s[0]["pos"] - 1, s[-1]["pos"])]
                if not adj or any(e["type"] not in boring for c in s for e in self.verified(c["clip_id"])):
                    continue
                if len(s) >= R.SUSTAIN_CLIPS and all(self.verified_change(x) for x in adj):
                    continue
                bad = min(adj, key=lambda x: self.S4_by_edge[x]["numbers"]["appearance"]["value"] or 0)
                break
            if bad is None:
                break
            splits.discard(bad)
            dropped.append(bad)
            self.S4_by_edge[bad]["applied"] = False
            self.S4_by_edge[bad]["not_applied_because"] = ("SP4: bounds a segment without its own intervention event "
                                                          "that is not a sustained, verified change of target or activity")
        split_groups = {self.group_of[self.clips[[c["pos"] for c in self.clips].index(e)]["clip_id"]] for e in splits}
        init = [[c for c in self.clips if c["clip_id"] in g] for g in self.groups]
        final = R.segments_from(self.clips, (start - merges) | splits)
        mk = lambda segs, names: [{"segment": n, "key": f"{s[0]['clip_id']}..{s[-1]['clip_id']}",
                                   "clips": [c["clip_id"] for c in s]} for s, n in zip(segs, names)]
        fnames = R.name_segments(final, self.group_of, {g: True for g in split_groups})
        return {"initial": mk(init, self.gnames), "final": mk(final, fnames),
                "removed_boundaries": sorted(merges), "added_boundaries": sorted(splits), "sp4_dropped": dropped,
                "modified": [n for n, s in zip(fnames, final) if n not in self.gnames]}

    def verified_change(self, e):
        """An applied split whose S4 verdict is a change of target or activity, not low confidence, cited both sides."""
        r = self.S4_by_edge[e]
        s = r["screen"] or {}
        return (s.get("verdict") in R.CHANGE and s.get("confidence") != "low"
                and all(any(c["side"] == side and R.cited(c) for c in r["citations"]) for side in ("left", "right")))

    # ------------------------------------------------------------ S6: pairwise step comparison
    def seg_info(self, seg):
        cl = seg["clips"]
        a, b = self.ctx["clips"][self.ctx["pos"][cl[0]]], self.ctx["clips"][self.ctx["pos"][cl[-1]]]
        mid = (a["start_s"] + b["end_s"]) / 2 / self.total_s
        ev = [e for c in cl for e in self.verified(c)]
        n_fr = sum(self.store[c]["n_frames"] for c in cl)
        n_in = sum(self.store[c]["n_instrument"] for c in cl)
        m = R.match_scores(ev, self.prof)
        prior = R.prior_step(mid, self.K)
        return {"mid_frac": round(mid, 4), "duration_s": round(b["end_s"] - a["start_s"], 2), "events": ev, "m": m,
                "prior": prior, "instrument_share": n_in / n_fr if n_fr else 0.0, "n_frames": n_fr,
                "codes": self.codes(ev)}

    @staticmethod
    def codes(ev):
        c = {}
        for e in ev:
            c[e["type"]] = c.get(e["type"], 0) + 1
        return ", ".join(f"{k}x{v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])) or "no verified events"

    def segment_evidence(self, info):
        ev = sorted(info["events"], key=lambda e: (e["type"] not in R.MOD, -R.RANK[e["grade"]], e["clip"]))
        lines, n, omitted = [], 0, 0
        for e in ev:                                      # the one line the quote was matched to (pilot: all labels)
            t = f"- {e['type']} [{e['line']}] \"{e['quote']}\" ({e['grade']})"
            if n + len(t) > MAX_EVENTS_CHARS:
                omitted += 1
                continue
            lines.append(t)
            n += len(t)
        if omitted:
            lines.append(f"(+{omitted} lower-priority events omitted)")
        chosen = list(dict.fromkeys([e["line"] for e in ev if e.get("line")]))[:MAX_LINES]
        store = {k: v for c in self.store.values() for k, v in c["lines"].items()}
        raw = [R.render_line(l, store[l]) for l in chosen if l in store]
        return "\n".join(lines) or "none", "\n".join(raw) or "none", store

    def pair_context(self, seg, info, prev_codes, next_codes):
        """Prompt fields shared by every presentation for one segment, and the label store for citation checks."""
        events, lines, store = self.segment_evidence(info)
        return dict(RULES=self.rules, DURATION=f"{info['duration_s']:.1f}", N_CLIPS=len(seg["clips"]),
                    INSTRUMENT_SHARE=f"{info['instrument_share']:.0%}", EVENTS=events, LINES=lines, PREV=prev_codes,
                    NEXT=next_codes), store

    def compare(self, seg, base, store, x, y, expand=True):
        """One presentation: step x as option 1, step y as option 2."""
        tpl, schema = self.tpl["staged_pairwise_comparison"]
        kw = dict(base, OPTION_1=self.prof[x]["text"], OPTION_2=self.prof[y]["text"],
                  SCHEMA=json.dumps(schema, separators=(",", ":")))
        prompt = fill(tpl, **kw)
        obj, rec = self.ask("staged_pairwise_comparison", prompt, "pairwise")
        expanded = None
        if obj and expand:
            req = [l for l in obj.get("need_more_evidence", []) if l in store and l.split(".")[0] in seg["clips"]
                   and l not in prompt][:8]
            if req:                                      # one bounded expansion; only the second answer counts
                prompt2 = fill(tpl, **{**kw, "LINES": kw["LINES"] + "\n" + "\n".join(R.render_line(l, store[l]) for l in req)})
                obj2, rec2 = self.ask("staged_pairwise_comparison", prompt2, "pairwise_expanded")
                expanded = {"labels": req, "request": rec2["attempts"][-1]["key"], "first": obj}
                obj, prompt, rec = obj2, prompt2, rec2
        res = {"a": x, "b": y, "winner": obj["winner"] if obj else None, "valid": obj is not None,
               "request": rec["attempts"][-1]["key"], "expanded": expanded}
        if obj:
            for key in ("support_1", "support_2"):
                res[key] = [R.check_citation([c["label"]], c["quote"], store, prompt) for c in obj[key]]
            w = obj["winner"]
            if w in ("1", "2") and not any(R.cited(c) and c["grade"] in R.SUPPORT for c in res[f"support_{w}"]):
                res["v7"] = f"winner {w} without verified support -> tie"
                res["winner"] = "tie"
            res["confidence"], res["raw_winner"] = obj["confidence"], w
            res["contradiction"] = obj["contradiction"]
        return res

    def judge(self, seg, info, cands, prev_codes, next_codes, known=None):
        """Every shortlisted pair in both orders; presentations in `known` ({(x, y): result}) are reused, not re-asked."""
        base, store = self.pair_context(seg, info, prev_codes, next_codes)
        results = [(known or {}).get((x, y)) or self.compare(seg, base, store, x, y)
                   for i, a in enumerate(cands) for b in cands[i + 1:] for x, y in ((a, b), (b, a))]
        w, diag = R.aggregate(cands, results)
        return results, w, diag

    def assess(self, segs, add=None, reuse=None, only=None, known=None):
        """Assess segments in their sequence context. reuse: {key: earlier assessment} kept unchanged (plan: re-assess
        modified segments only); only: segment names to assess (others are skipped); add: {segment: [steps]} joined
        to the shortlist; known: {key: earlier assessment} whose judged presentations are reused."""
        out = []
        for i, seg in enumerate(segs):
            if reuse and seg["key"] in reuse:
                out.append(reuse[seg["key"]])
                continue
            if only is not None and seg["segment"] not in only:
                continue
            info = self.seg_info(seg)
            cands = sorted(set(R.shortlist(info["m"], info["prior"], self.K)) | set((add or {}).get(seg["segment"], ())))
            kn = {(r["a"], r["b"]): r for r in known[seg["key"]]["results"]} if known and seg["key"] in known else None
            prev_codes = self.seg_info(segs[i - 1])["codes"] if i else "outside the assessed window"
            next_codes = self.seg_info(segs[i + 1])["codes"] if i + 1 < len(segs) else "outside the assessed window"
            results, w, diag = self.judge(seg, info, cands, prev_codes, next_codes, kn)
            inactive = info["instrument_share"] == 0 and not self.continues_neighbour(seg)
            V = R.emissions(info["m"], w, cands, self.K, inactive)
            out.append({"segment": seg["segment"], "key": seg["key"], "clips": seg["clips"], "candidates": cands,
                        "prior": info["prior"], "mid_frac": info["mid_frac"], "duration_s": info["duration_s"],
                        "instrument_share": round(info["instrument_share"], 3), "codes": info["codes"],
                        "match": {j: round(v, 3) for j, v in info["m"].items()}, "win_rate": w, "diagnostics": diag,
                        "results": results, "V": V, "O": R.order_prior(info["mid_frac"], self.K),
                        "inactive_discontinuous": inactive})
        return out

    def continues_neighbour(self, seg):
        """An S4 continuity verdict at either outer edge of the segment."""
        p0, p1 = self.ctx["pos"][seg["clips"][0]], self.ctx["pos"][seg["clips"][-1]]
        return any(r["screen"] and r["screen"]["verdict"] in R.CONTINUE for r in self.S4 if r["edge"] in (p0 - 1, p1))

    # ------------------------------------------------------------ S7: decoding
    def decode(self, A, lam):
        Vs, Os = [a["V"] for a in A], [a["O"] for a in A]
        labels, total = R.decode(Vs, Os, self.K, lam, free_start=True)
        rows = []
        for a, lab in zip(A, labels):
            at = R.attribute(a["V"], lab)
            p = self.prof.get(lab)
            amb = (at["decided_by"] != "visual" or (p and p["observability"] != "observable") or a["duration_s"] < 3
                   or (lab is not None and lab not in a["candidates"])
                   or (lab is not None and not any(e["grade"] in ("frame", "clear") and e["type"] in p["types"]
                                                   for c in a["clips"] for e in self.verified(c))))
            rows.append({"segment": a["segment"], "step": lab, **at, "untested_step": lab is not None and lab not in a["candidates"],
                         "ambiguous": bool(amb)})
        fixed = None
        if len(A) >= self.K:
            fl, ft = R.decode_fixed(Vs, Os, self.K, lam)
            fixed = {"labels": fl, "total": ft}
        return {"lambda": lam, "total": total, "groups": rows, "fixed": fixed,
                "unmatched_steps": sorted(set(range(1, self.K + 1)) - set(labels))}

    def decodes(self, A):
        return {"visual_only": self.decode(A, 0.0), "soft_order": self.decode(A, R.LAMBDA),
                "order_only": {"groups": [{"segment": a["segment"], "step": s} for a, s in
                                          zip(A, R.order_only([a["mid_frac"] for a in A], self.K))]}}

    # ------------------------------------------------------------ S8: deterministic audit
    def audit(self, A, D):
        """Flags on the soft-order decode; untested labels (capped at max_rechecks segments) are re-judged with the
        step added to the shortlist, reusing every presentation already judged; one re-decode."""
        flags = R.audit_checks(A, D["soft_order"]["groups"], self.prof)
        add = {}
        for f in flags:
            if f["recheck_add"] is not None and (f["segment"] in add or len(add) < self.max_rechecks):
                add.setdefault(f["segment"], []).append(f["recheck_add"])
        recheck = {a["segment"]: a for a in (self.assess(self.S5["final"], add=add, only=set(add),
                                                         known={a["key"]: a for a in A}) if add else [])}
        A2 = [recheck.get(a["segment"], a) for a in A]
        D2 = self.decodes(A2) if recheck else None
        changed = ([(a["segment"], x["step"], y["step"]) for a, x, y in
                    zip(A2, D["soft_order"]["groups"], D2["soft_order"]["groups"]) if x["step"] != y["step"]] if D2 else [])
        return {"flags": flags, "rechecked": add, "changed": changed,
                "flags_after": R.audit_checks(A2, D2["soft_order"]["groups"], self.prof) if D2 else None}, recheck, D2

    # ------------------------------------------------------------ run
    def save(self, name, obj):
        write_json(obj, self.out / "state" / f"{name}.json")

    def run(self):
        t0 = time.time()
        print(f"{self.case}: groups {self.gnames[0]}-{self.gnames[-1]}, {len(self.clips)} clips", flush=True)
        self.S2 = {c["clip_id"]: self.clip_events(c["clip_id"]) for c in self.clips}
        self.save("S2_events", self.S2)
        self.S3 = {cid: bool(self.challenge_claims(ce)) for cid, ce in self.S2.items()}
        self.save("S3_verified", {cid: {"challenged": self.S3[cid], "verified": self.verified(cid),
                                        "all_events": self.S2[cid]["events"]} for cid in self.S2})
        self.S4 = [self.screen_edge(i) for i in range(len(self.clips) - 1)]
        self.S4_by_edge = {r["edge"]: r for r in self.S4}
        for r in self.S4:
            if r["proposal"]["action"] != "none":
                self.challenge_edge(r)
        self.S5 = self.refine()
        self.save("S4_edges", [{k: v for k, v in r.items() if not k.startswith("_")} for r in self.S4])
        self.save("S5_segmentations", self.S5)
        A0 = self.assess(self.S5["initial"])
        A1 = self.assess(self.S5["final"], reuse={a["key"]: a for a in A0})
        self.save("S6_pairwise", {"initial": A0, "final": A1})
        D0, D1 = self.decodes(A0), self.decodes(A1)
        au, recheck, D2 = self.audit(A1, D1)
        self.save("S7_decode", {"initial": D0, "final": D1, "after_audit": D2})
        self.save("S8_audit", {**au, "rechecks": recheck})
        self.rechecks = list(recheck.values())
        self.wall_s = round(time.time() - t0, 1)
        self.write_outputs(A0, A1, D0, D1, D2, au)

    # ------------------------------------------------------------ metrics, manifest, report
    def write_outputs(self, A0, A1, D0, D1, D2, au):
        M = metrics(self, A0, A1, D0, D1, D2, au)
        write_json(M, self.out / "pilot_metrics.json")
        man = {"case": self.case, "run": self.out.name, "groups": [self.gnames[0], self.gnames[-1]],
               "inputs": self.inputs, "prompts": {t: sha(PROMPTS / f"{t}.md") for t in ("staged_rules",) + TASKS},
               "model": self.llm.meta or "all responses from cache (model not loaded in this run)",
               "parameters": {k: getattr(R, k) for k in ("BAND_L", "BAND_H", "K_SHORT", "K_CAP", "WINDOW", "TAU",
                                                         "THETA_NULL", "NULL_ACTIVE", "SKIP", "BACK", "POS", "LAMBDA",
                                                         "EDGE_FRAMES")} | {"max_new_tokens": MAX_NEW_TOKENS},
               "modifications_from_plan": MODIFICATIONS,
               "not_read": ["ground truth", "evaluation outputs", "Opus/Claude predictions", "images or video"],
               "wall_s": self.wall_s,
               "state_sha256": {p.name: sha(p) for p in sorted((self.out / "state").glob("*.json"))}}
        write_json(man, self.out / "manifest.json")
        (self.out / "pilot_report.md").write_text(report(self, M, A0, A1, D0, D1, D2, au))
        print(json.dumps(M["summary"], indent=1), flush=True)


# ---------------------------------------------------------------- pilot metrics
def metrics(v, A0, A1, D0, D1, D2, au):
    log = list({r["attempts"][0]["key"]: r for r in v.log}.values())   # a re-asked prompt is a cache hit, not a request
    att = [a for r in log for a in r["attempts"]]
    by_task = {}
    for r in log:
        t = by_task.setdefault(r["task"], {"requests": 0, "valid": 0, "first_try_valid": 0, "retried": 0, "soft_errors": 0,
                                           "json_how": {}, "truncated": 0, "_in": [], "_out": [], "_s": [], "_vram": []})
        t["requests"] += 1
        t["valid"] += r["valid"]
        t["first_try_valid"] += not r["attempts"][0]["fatal"]
        t["retried"] += len(r["attempts"]) > 1
        for a in r["attempts"]:
            t["soft_errors"] += bool(a["soft"])
            t["json_how"][a["json"]] = t["json_how"].get(a["json"], 0) + 1
            t["truncated"] += bool(a["hit_max_tokens"])
            for k, f in (("_in", "input_tokens"), ("_out", "output_tokens"), ("_s", "generate_s"), ("_vram", "peak_vram_gb")):
                if a.get(f) is not None:
                    t[k].append(a[f])
    for t in by_task.values():
        for k, name in (("_in", "input_tokens"), ("_out", "output_tokens"), ("_s", "generate_s"), ("_vram", "peak_vram_gb")):
            x = t.pop(k)
            t[name] = {"mean": round(st.mean(x), 1), "max": max(x), "sum": round(sum(x), 1)} if x else None

    def cite_stats(cs):
        n = len(cs)
        return {"n": n, "label_valid": sum(bool(c["labels_valid"]) and not c["labels_invalid"] for c in cs),
                "exact": sum(c["match"] == "exact" for c in cs), "near": sum(c["match"] == "near" for c in cs),
                "wrong_label": sum(c["match"] == "wrong_label" for c in cs), "none": sum(c["match"] == "none" for c in cs)}
    ev = [e for ce in v.S2.values() for e in ce["events"]]
    allA = assessments(v, A0, A1)
    pres = list({r["request"]: r for a in allA for r in a["results"]}.values())   # unique presentations
    cites = {"S2_events": cite_stats(ev),
             "S4_screen": cite_stats([c for r in v.S4 for c in r["citations"]]),
             "S4b_challenge": cite_stats([c for r in v.S4 if r.get("challenge") for c in r["challenge"]["citations"]]),
             "S6_support": cite_stats([c for r in pres for k in ("support_1", "support_2") for c in r.get(k, [])])}
    status = {}
    for e in ev:
        status[e["status"]] = status.get(e["status"], 0) + 1
    verdicts = {}
    for r in v.S4:
        vv = (r["screen"] or {}).get("verdict", "invalid")
        verdicts.setdefault(r["kind"], {})
        verdicts[r["kind"]][vv] = verdicts[r["kind"]].get(vv, 0) + 1
    props = [r for r in v.S4 if r["proposal"]["action"] != "none"]
    pairs = {}
    for i, a in enumerate(allA):              # per assessment: a re-check holds the same pair again
        for r in a["results"]:
            pairs.setdefault((i, tuple(sorted((r["a"], r["b"])))), []).append((r, a))
    pair_rows = []
    for (key, (x, y)), rs in pairs.items():
        a = rs[0][1]
        wins = [r["winner"] for r, _ in rs]
        strict = [(r["a"] if r["winner"] == "1" else r["b"]) for r, _ in rs if r["winner"] in ("1", "2")]
        outcome = ("consistent" if len(strict) == 2 and strict[0] == strict[1] else
                   "flip" if len(strict) == 2 else "one_sided" if len(strict) == 1 else
                   "invalid" if None in wins else "tie_or_neither")
        same = bool(set(v.prof[x]["types"]) & set(v.prof[y]["types"]))
        pair_rows.append({"segment": a["segment"], "index": key,
                          "assessment": "recheck" if key >= len(allA) - len(v.rechecks) else "first",
                          "pair": [x, y], "same_activity": same, "winners_by_order": wins,
                          "outcome": outcome, "winner": strict[0] if outcome == "consistent" else None,
                          "match": [a["match"][x], a["match"][y]]})
    oc = lambda rows: {k: sum(r["outcome"] == k for r in rows) for k in ("consistent", "flip", "one_sided", "tie_or_neither", "invalid")}
    winners = {}
    for r in pres:
        winners[str(r["winner"])] = winners.get(str(r["winner"]), 0) + 1
    first = sum(r["winner"] == "1" for r in pres)
    second = sum(r["winner"] == "2" for r in pres)
    spread = [max(x for x in a["win_rate"].values() if x is not None) - min(x for x in a["win_rate"].values() if x is not None)
              for a in allA if any(x is not None for x in a["win_rate"].values())]
    unique_top = sum(1 for a in allA if (lambda w: len(w) > 1 and sorted(w)[-1] - sorted(w)[-2] >= 0.25)(
        [x for x in a["win_rate"].values() if x is not None]))
    dec = lambda D: {k: sum(g["decided_by"] == k for g in D["groups"]) for k in ("visual", "order_tiebreak", "order_override")}
    vram = [a["peak_vram_gb"] for a in att if a.get("peak_vram_gb")]
    summary = {
        "requests": len(log), "attempts": len(att), "generated_this_run": sum(1 for a in att if a.get("generate_s")),
        "json_valid_final": f"{sum(r['valid'] for r in log)}/{len(log)}",
        "json_valid_first_try": f"{sum(not r['attempts'][0]['fatal'] for r in log)}/{len(log)}",
        "peak_vram_gb_max": max(vram) if vram else None, "max_input_tokens": max((a.get("input_tokens") or 0) for a in att),
        "generate_s_total": round(sum(a.get("generate_s") or 0 for a in att), 1), "wall_s": v.wall_s,
        "pair_outcomes_all": oc(pair_rows), "pair_outcomes_first_pass": oc([r for r in pair_rows if r["assessment"] == "first"]), "pair_outcomes_same_activity": oc([r for r in pair_rows if r["same_activity"]]),
        "presentation_winners": winners, "first_vs_second_strict": [first, second],
        "segments_with_clear_top_candidate": f"{unique_top}/{len(allA)}",
        "mean_win_rate_spread": round(st.mean(spread), 3) if spread else None,
        "edges_screened": len(v.S4), "edge_proposals": len(props), "edge_changes_applied": sum(bool(r.get("applied")) for r in props),
        "decided_by_final_soft": dec((D2 or D1)["soft_order"]),
        "audit_flags": {k: sum(f["type"] == k for f in au["flags"]) for k in dict.fromkeys(f["type"] for f in au["flags"])},
    }
    return {"summary": summary, "by_task": by_task, "citations": cites, "event_status": status,
            "edge_verdicts": verdicts, "pairs": pair_rows}


def assessments(v, A0, A1):
    """Every distinct assessment in run order: initial, modified final segments, audit re-checks."""
    return A0 + [a for a in A1 if a not in A0] + v.rechecks


def step_text(l):
    return "unmatched" if l is None else str(l)


def visual_text(g):
    """The unique visual best, or how many options tied for it (the pilot printed the lowest step id of a tie)."""
    return step_text(g["visual_best"]) if len(g["visual_ties"]) == 1 else f"tie of {len(g['visual_ties'])}"


def report(v, M, A0, A1, D0, D1, D2, au):
    S = M["summary"]
    L = [f"# V3 pilot: {v.case}, groups {v.gnames[0]}-{v.gnames[-1]} ({len(v.clips)} clips)", "",
         "Development run. No ground truth, evaluation output or Opus prediction was read.", "",
         "## Summary", "```json", json.dumps(S, indent=1), "```", "",
         "## Requests by task", "| task | req | valid | first-try | retried | soft err | trunc | in mean/max | out mean/max | s mean/sum | VRAM max |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, x in M["by_task"].items():
        f = lambda d, a, b: f"{d[a]}/{d[b]}" if d else "-"
        L.append(f"| {t} | {x['requests']} | {x['valid']} | {x['first_try_valid']} | {x['retried']} | {x['soft_errors']} | "
                 f"{x['truncated']} | {f(x['input_tokens'], 'mean', 'max')} | {f(x['output_tokens'], 'mean', 'max')} | "
                 f"{f(x['generate_s'], 'mean', 'sum')} | {x['peak_vram_gb']['max'] if x['peak_vram_gb'] else '-'} |")
    L += ["", "## Citation accuracy", "| stage | n | labels valid | exact | near | wrong label | none |", "|---|---|---|---|---|---|---|"]
    for k, c in M["citations"].items():
        L.append(f"| {k} | {c['n']} | {c['label_valid']} | {c['exact']} | {c['near']} | {c['wrong_label']} | {c['none']} |")
    L += ["", f"Clip events by status: {json.dumps(M['event_status'])}", "",
          "## Boundary screening (note-blind)", f"Verdicts: `{json.dumps(M['edge_verdicts'])}`", "",
          "| edge | kind | groups | motion | appear. | verdict | conf | proposal | challenge stands | applied |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in v.S4:
        n, s = r["numbers"], r["screen"] or {}
        pv = lambda x: "-" if x["value"] is None else f"{x['value']:.0%}{'' if x['reliability'] == 'ok' else '*'}"
        ch = r.get("challenge", {}).get("response")
        L.append(f"| {r['edge']} | {r['kind']} | {'|'.join(dict.fromkeys(r['groups']))} | {pv(n['motion'])} | "
                 f"{pv(n['appearance'])} | {s.get('verdict', 'invalid')}{' (V6)' if r['v6_note'] else ''} | "
                 f"{s.get('confidence', '-')} | {r['proposal']['action']} {r['proposal']['rule']} | "
                 f"{'-' if ch is None else ch['stands']} | {bool(r.get('applied'))} |")
    L += ["", f"Removed boundaries (merges): {v.S5['removed_boundaries']}; added (splits): {v.S5['added_boundaries']}; "
          f"SP4 dropped: {v.S5['sp4_dropped']}", "",
          "Final segments: " + ", ".join(f"{s['segment']} ({s['key']})" for s in v.S5["final"]), "",
          "## Pairwise step comparison", "| segment | prior | candidates | match | win rate | consistent/flip/one-sided/tie |",
          "|---|---|---|---|---|---|"]
    for i, a in enumerate(assessments(v, A0, A1)):
        d = a["diagnostics"]
        L.append(f"| {a['segment']} | {a['prior']} | {a['candidates']} | "
                 f"{ {j: a['match'][j] for j in a['candidates']} } | "
                 f"{ {j: (None if x is None else round(x, 2)) for j, x in a['win_rate'].items()} } | "
                 f"{d['consistent']}/{d['flips']}/{sum(1 for r in M['pairs'] if r['index'] == i and r['outcome'] == 'one_sided')}/{d['ties']}+{d['neither']}n |")
    L += ["", "Pairs (both presentation orders):", "", "| segment | assessment | pair | same activity | winners (AB, BA) | outcome |", "|---|---|---|---|---|---|"]
    for r in M["pairs"]:
        L.append(f"| {r['segment']} | {r['assessment']} | {r['pair']} | {r['same_activity']} | {r['winners_by_order']} | {r['outcome']} |")
    for name, D in (("initial", D0), ("final", D1), ("final after audit", D2)):
        if not D:
            continue
        L += ["", f"## Decoding: {name}", "| segment | order-only | visual-only | soft order (λ=0.5) | decided_by | visual best "
              "| V(best) - V(label) | V(label) - runner-up | ambiguous |", "|---|---|---|---|---|---|---|---|---|"]
        for o, x, y in zip(D["order_only"]["groups"], D["visual_only"]["groups"], D["soft_order"]["groups"]):
            L.append(f"| {y['segment']} | {step_text(o['step'])} | {step_text(x['step'])} | {step_text(y['step'])} | "
                     f"{y['decided_by']} | {visual_text(y)} | {y['visual_margin']} | {y['runner_up_gap']} | {y['ambiguous']} |")
    L += ["", "## Audit (deterministic)", "| segment | flag | detail | re-check adds |", "|---|---|---|---|"]
    L += [f"| {f['segment']} | {f['type']} | {f['detail']} | {'-' if f['recheck_add'] is None else f['recheck_add']} |"
          for f in au["flags"]]
    L += ["", f"Re-checked: {au['rechecked'] or 'none'}; label changes after re-check: {au['changed'] or 'none'}", "",
          "## Step profiles as shown to the judge (anatomy masked)", ""]
    L += [f"- {j}: {p['text']}" for j, p in v.prof.items()]
    L += ["", "## Modifications from the plan", ""] + [f"- {m}" for m in MODIFICATIONS]
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="v3_pilot")
    p.add_argument("--groups", default="13-19", help="1-based inclusive range of dp:vjepa+dino refined groups")
    p.add_argument("--notes-run", default="v2", help="note_steps run (steps_reviewed.json)")
    p.add_argument("--max-rechecks", type=int, default=3)
    a = p.parse_args()
    g = tuple(int(x) for x in a.groups.split("-"))
    V3(a.case, a.outputs, a.run, g, a.notes_run, a.max_rechecks).run()


if __name__ == "__main__":
    main()
