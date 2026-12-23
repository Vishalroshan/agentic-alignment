"""V3 prompt experiment on the frozen V3 pilot (no ground truth, evaluation output or Opus prediction is read).

    python -m procedural_alignment.experiments.prompt_format_test --case case_a      # vlm_qwen35 env; writes <run>/ only

1. Prompting: A absolute compatibility (prompt_test_absolute_compatibility, from compat_v1), B pairwise (staged_pairwise_comparison, post-pilot format),
   C contrastive (prompt_test_contrastive_compatibility) on a fixed subset of the pilot's comparisons, each pair in both presentation
   orders, with identical evidence (pilot S2/S3 verified events rendered by V3.pair_context). No evidence expansion.
2. Decoder sweep over the pilot's cached S6 assessments for several note-order weights (no model calls).
3. Replay of revised SP4 and of the deterministic S8 audit over the pilot's cached S4/S6 (no model calls).
All outputs are hashed in manifest.json before any evaluation; nothing here evaluates.
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

from alignment_common.timeline import write_json

from .. import staged_rules as R
from ..staged_reasoning import V3, fill, sha, template, PROMPTS

# (segment, step, step): the pilot's first-pass comparisons, chosen by pilot outcome and activity, never by label.
PAIRS = [("G19", 5, 6), ("G19", 5, 7), ("G19", 5, 8), ("G19", 6, 7),        # same activity: one-sided, consistent, flip
         ("G17", 3, 4), ("G15", 3, 4), ("G18", 5, 6), ("G13", 3, 4),        # same activity: one-sided x3, all-neither
         ("G17", 3, 5), ("G15", 2, 4), ("G18", 4, 5)]                       # different activity: consistent, one-sided
LAMBDAS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
GRADE = {"compatible": 2, "partial": 1, None: 0, "incompatible": -1}
METHODS = {"A": "prompt_test_absolute_compatibility", "B": "staged_pairwise_comparison", "C": "prompt_test_contrastive_compatibility"}


def revive(a):
    """An assessment read back from JSON: integer step keys, None for unmatched."""
    k = lambda d: {None if x == "null" else int(x): y for x, y in d.items()}
    return {**a, "V": k(a["V"]), "O": k(a["O"]), "match": k(a["match"]), "win_rate": k(a["win_rate"])}


def from_pilot(v, pilot):
    st_ = lambda n: json.load(open(pilot / "state" / f"{n}.json"))
    S3 = st_("S3_verified")
    v.S2 = {cid: {**ce, "events": S3[cid]["all_events"]} for cid, ce in st_("S2_events").items()}   # after S3
    v.S4 = st_("S4_edges")
    v.S4_by_edge = {r["edge"]: r for r in v.S4}
    v.S5 = st_("S5_segmentations")
    S6, S8 = st_("S6_pairwise"), st_("S8_audit")
    return [revive(a) for a in S6["initial"]], [revive(a) for a in S6["final"]], \
        {s: revive(a) for s, a in S8["rechecks"].items()}


def find_quote(q, store, prompt):
    """Method A gives no labels: the best printed line containing the quote (exact before near)."""
    hits = [(R.quote_match(q, l["text"]), lab) for lab, l in store.items() if lab in prompt]
    hits = [h for h in hits if h[0] != "none"]
    best = min(hits, key=lambda h: h[0] != "exact") if hits else ("none", None)
    return {"match": best[0], "line": best[1], "labels_valid": [], "grade": store[best[1]]["grade"] if best[1] else None}


def check_winner(w, cites):
    """V7 for every method: a strict winner needs a counted, non-weak citation on its own side; else tie."""
    if w in ("1", "2") and not any(c["option"] == w and R.cited(c) and c["grade"] in R.SUPPORT for c in cites):
        return "tie", True
    return w, False


def present(v, method, seg, base, store, x, y):
    """One presentation (x as option 1) with one method -> common record."""
    if method == "B":
        r = v.compare(seg, base, store, x, y, expand=False)
        cites = [{**c, "option": o} for o in ("1", "2") for c in r.get(f"support_{o}", [])]
        return {"winner": r["winner"], "raw_winner": r.get("raw_winner"), "valid": r["valid"], "request": r["request"],
                "cites": cites, "v7": bool(r.get("v7"))}
    tpl, schema = v.tpl[METHODS[method]]
    kw = dict(base, OPTION_1=v.prof[x]["text"], OPTION_2=v.prof[y]["text"], SCHEMA=json.dumps(schema, separators=(",", ":")))
    if method == "A":
        kw.pop("RULES"), kw.pop("SCHEMA")              # compat_v1 has neither
    prompt = fill(tpl, **kw)
    obj, rec = v.ask(METHODS[method], prompt, METHODS[method])
    out = {"winner": None, "raw_winner": None, "valid": obj is not None, "request": rec["attempts"][-1]["key"],
           "cites": [], "v7": False}
    if obj is None:
        return out
    if method == "A":
        g = {str(a["option"]): a for a in obj["assessments"]}
        grades = {o: GRADE[g[o]["compatibility"] if o in g else None] for o in ("1", "2")}
        out["grades"] = {o: (g[o]["compatibility"] if o in g else "unclear") for o in ("1", "2")}
        out["cites"] = [{**find_quote(q, store, prompt), "option": o, "quote": q} for o in g for q in g[o]["support"]]
        raw = ("1" if grades["1"] > grades["2"] else "2" if grades["2"] > grades["1"] else
               "tie" if grades["1"] >= 1 else "neither")
    else:
        out["distinguishing"] = obj["distinguishing"]
        out["shared"] = obj["shared"]
        out["cites"] = [{**R.check_citation([d["label"]], d["quote"], store, prompt), "option": d["option"],
                         "status": d["status"]} for d in obj["distinguishing"] if d["status"] != "not_observed"]
        raw = obj["winner"]
        obs = {o for o in ("1", "2") if any(c["option"] == o and c["status"] == "observed" and R.cited(c)
                                             and c["grade"] in R.SUPPORT for c in out["cites"])}
        out["rule_winner"] = (obs.pop() if len(obs) == 1 else "tie" if obs else "neither")
    out["raw_winner"] = raw
    sup = [c for c in out["cites"] if c.get("status", "observed") == "observed"]
    out["winner"], out["v7"] = check_winner(raw, sup)
    return out


def outcome(rs, x, y):
    """Pair outcome over both orders from step-level winners."""
    if any(r["winner"] is None for r in rs):
        return "invalid"
    strict = [r["a"] if r["winner"] == "1" else r["b"] for r in rs if r["winner"] in ("1", "2")]
    return ("consistent" if len(strict) == 2 and strict[0] == strict[1] else "flip" if len(strict) == 2 else
            "one_sided" if strict else "both_abstain")


def discriminative(r, mod_lines):
    """Counted citations on one option whose line is not cited for the other; and those on a modification-event line."""
    lines = {o: {c["line"] for c in r["cites"] if c["option"] == o and R.cited(c) and c.get("status", "observed") == "observed"}
             for o in ("1", "2")}
    only = (lines["1"] - lines["2"]) | (lines["2"] - lines["1"])
    win = lines.get(r["winner"], set()) - lines["2" if r["winner"] == "1" else "1"] if r["winner"] in ("1", "2") else set()
    return {"n": len(only), "n_mod": len(only & mod_lines), "winner_backed": bool(win), "winner_backed_mod": bool(win & mod_lines)}


def summarise(rows, pairs_out, log, tasks):
    valid = [r for r in rows if r["valid"]]
    cites = [c for r in valid for c in r["cites"]]
    strict = [r for r in valid if r["winner"] in ("1", "2")]
    oc = {k: sum(p["outcome"] == k for p in pairs_out) for k in ("consistent", "flip", "one_sided", "both_abstain", "invalid")}
    same = [p for p in pairs_out if p["same_activity"]]
    recs = list({x["attempts"][0]["key"]: x for x in log if x["task"] in tasks}.values())
    att = [a for x in recs for a in x["attempts"]]
    tot = lambda f: sum(a.get(f) or 0 for a in att)
    n = len(valid) or 1
    return {
        "presentations": len(rows), "valid": len(valid),
        "json_first_try": sum(not x["attempts"][0]["fatal"] for x in recs), "requests": len(recs), "retries": len(att) - len(recs),
        "pair_outcomes": oc, "pair_outcomes_same_activity": {k: sum(p["outcome"] == k for p in same) for k in oc},
        "order_agreement": round((oc["consistent"] + oc["both_abstain"]) / max(1, len(pairs_out) - oc["invalid"]), 3),
        "strict_consistency": round(oc["consistent"] / max(1, oc["consistent"] + oc["flip"] + oc["one_sided"]), 3),
        "abstention_rate": round(sum(r["winner"] in ("tie", "neither") for r in valid) / n, 3),
        "abstain_by_kind": {k: sum(r["winner"] == k for r in valid) for k in ("tie", "neither")},
        "v7_downgrades": sum(r["v7"] for r in valid),
        "first_position_wins": sum(r["winner"] == "1" for r in strict), "second_position_wins": sum(r["winner"] == "2" for r in strict),
        "citations": len(cites), "citations_counted": sum(R.cited(c) for c in cites),
        "citation_valid_rate": round(sum(R.cited(c) for c in cites) / len(cites), 3) if cites else None,
        "citation_match": {k: sum(c["match"] == k for c in cites) for k in ("exact", "near", "wrong_label", "none")},
        "discriminative_lines_mean": round(st.mean(r["disc"]["n"] for r in valid), 2) if valid else None,
        "discriminative_mod_lines_mean": round(st.mean(r["disc"]["n_mod"] for r in valid), 2) if valid else None,
        "presentations_with_discriminative": sum(r["disc"]["n"] > 0 for r in valid),
        "strict_winners_backed": f"{sum(r['disc']['winner_backed'] for r in strict)}/{len(strict)}",
        "strict_winners_backed_by_mod_line": f"{sum(r['disc']['winner_backed_mod'] for r in strict)}/{len(strict)}",
        "input_tokens_mean": round(tot("input_tokens") / max(1, len(att)), 1),
        "output_tokens_mean": round(tot("output_tokens") / max(1, len(att)), 1),
        "generate_s_total": round(tot("generate_s"), 1), "generate_s_mean": round(tot("generate_s") / max(1, len(att)), 1),
    }


def pilot_reference(v, A0, pilot):
    """B as run in the pilot (all-label event rendering, winner-first schema): the same pairs from the cached S6."""
    reqs = {json.loads(l)["key"]: json.loads(l) for l in open(pilot / "requests.jsonl")}
    by = {(a["segment"], r["a"], r["b"]): r for a in A0 for r in a["results"]}
    rows = []
    for g, x, y in PAIRS:
        for p, q in ((x, y), (y, x)):
            r = by[(g, p, q)]
            cites = [{**c, "option": o} for o in ("1", "2") for c in r.get(f"support_{o}", [])]
            rows.append({"method": "B_pilot", "segment": g, "pair": [x, y], "a": p, "b": q, "winner": r["winner"],
                         "raw_winner": r.get("raw_winner"), "valid": r["valid"], "request": r["request"], "cites": cites,
                         "v7": bool(r.get("v7"))})
    log = [{"task": "pilot", "attempts": [{"key": r["request"], "fatal": [], **{f: reqs[r["request"]].get(f) for f in
                                                                              ("input_tokens", "output_tokens", "generate_s")}}]}
           for r in rows if r["request"] in reqs]
    return rows, log


def sweep(v, A, label):
    out = {"assessments": label, "order_only": [s for s in R.order_only([a["mid_frac"] for a in A], v.K)], "lambdas": []}
    for lam in LAMBDAS:
        D = v.decode(A, lam)
        out["lambdas"].append({"lambda": lam, "labels": [g["step"] for g in D["groups"]], "total": D["total"],
                               "decided_by": [g["decided_by"] for g in D["groups"]],
                               "ambiguous": [g["ambiguous"] for g in D["groups"]]})
    return out


def step_of(r):
    return {"1": str(r["a"]), "2": str(r["b"])}.get(r["winner"], r["winner"] or "invalid")


def write_report(out):
    """report.md from the saved files only (no recomputation)."""
    M = json.load(open(out / "prompt_metrics.json"))
    P = json.load(open(out / "state" / "presentations.json"))
    S = json.load(open(out / "state" / "decoder_sweep.json"))
    X = json.load(open(out / "state" / "replays.json"))
    man = json.load(open(out / "manifest.json"))
    ms = [m for m in ("A", "B", "C", "B_pilot") if m in M]
    if "B_pilot" in M:                                  # the pilot's retries are not linked to its presentations
        M["B_pilot"]["summary"]["json_first_try"] = "n/a"
    row = lambda name, f: f"| {name} | " + " | ".join(str(f(M[m]["summary"])) for m in ms) + " |"
    oc = lambda k: lambda s: s["pair_outcomes"][k]
    L = ["# V3 prompt experiment (case_a, pilot window G13-G19)", "",
         "Predictions only. No ground truth, evaluation output or Opus prediction was read; every output file was hashed "
         "in manifest.json (frozen_sha256) before any evaluation.", "",
         f"{len(P['pairs'])} pairs from the pilot's first-pass comparisons, each in both presentation orders, with identical "
         "evidence for every method. A = absolute compatibility (compat_v1 adapted), B = pairwise (post-pilot format), "
         "C = contrastive, B_pilot = the pilot's cached B replies for the same pairs (old evidence rendering and format; "
         "reference only). The same V7 rule applies to all: a winner without a counted non-weak citation on its own "
         "side becomes a tie.", "",
         "## Metrics", "| metric | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms),
         row("valid / presentations", lambda s: f"{s['valid']}/{s['presentations']}"),
         row("JSON valid first try / requests", lambda s: f"{s['json_first_try']}/{s['requests']}".replace("n/a/", "n/a, ")),
         row("pairs consistent", oc("consistent")), row("pairs flip", oc("flip")), row("pairs one-sided", oc("one_sided")),
         row("pairs both abstain", oc("both_abstain")), row("pairs invalid", oc("invalid")),
         row("order agreement (consistent + both abstain)", lambda s: s["order_agreement"]),
         row("strict consistency (consistent / any winner)", lambda s: s["strict_consistency"]),
         row("same-activity pairs: consistent / flip / one-sided / abstain", lambda s: "/".join(
             str(s["pair_outcomes_same_activity"][k]) for k in ("consistent", "flip", "one_sided", "both_abstain"))),
         row("abstention rate (presentations)", lambda s: s["abstention_rate"]),
         row("tie / neither", lambda s: f"{s['abstain_by_kind']['tie']}/{s['abstain_by_kind']['neither']}"),
         row("V7 downgrades", lambda s: s["v7_downgrades"]),
         row("strict wins: position 1 / 2", lambda s: f"{s['first_position_wins']}/{s['second_position_wins']}"),
         row("citations counted / given", lambda s: f"{s['citations_counted']}/{s['citations']}"),
         row("citation valid rate", lambda s: s["citation_valid_rate"]),
         row("exact / near / wrong label / not found", lambda s: "/".join(str(s["citation_match"][k]) for k in
                                                                         ("exact", "near", "wrong_label", "none"))),
         row("discriminative lines per presentation", lambda s: s["discriminative_lines_mean"]),
         row("... on modification-event lines", lambda s: s["discriminative_mod_lines_mean"]),
         row("strict winners backed by a discriminative line", lambda s: s["strict_winners_backed"]),
         row("... by a modification-event line", lambda s: s["strict_winners_backed_by_mod_line"]),
         row("input tokens mean", lambda s: s["input_tokens_mean"]), row("output tokens mean", lambda s: s["output_tokens_mean"]),
         row("generation s mean / total", lambda s: f"{s['generate_s_mean']}/{s['generate_s_total']}"), ""]
    if "model_vs_rule_winner_agree" in M.get("C", {}).get("summary", {}):
        L += [f"C: the model's winner agrees with the winner implied by its own validated distinguishing changes in "
              f"{M['C']['summary']['model_vs_rule_winner_agree']} presentations.", ""]
    L += ["## Pairs (winning step in order AB, BA)", "| segment | pair | same activity | " + " | ".join(ms) + " |",
          "|---|---|---|" + "---|" * len(ms)]
    for i, (g, x, y) in enumerate(P["pairs"]):
        cells = []
        for m in ms:
            rs = [r for r in P["presentations"] if r["method"] == m and r["segment"] == g and r["pair"] == [x, y]]
            cells.append(f"{', '.join(step_of(r) for r in rs)} ({M[m]['pairs'][i]['outcome']})")
        L.append(f"| {g} | {x} vs {y} | {M[ms[0]]['pairs'][i]['same_activity']} | " + " | ".join(cells) + " |")
    for sw in S:
        L += ["", f"## Decoder sweep: {sw['assessments']}", "No model calls. `u` = unmatched; `*` = not decided by the visual "
              "evidence (order tiebreak or override).", "",
              "| lambda | " + " | ".join(f"S{i + 1}" for i in range(len(sw["order_only"]))) + " | total |",
              "|---|" + "---|" * (len(sw["order_only"]) + 1),
              "| order-only | " + " | ".join(str(x) for x in sw["order_only"]) + " | - |"]
        for l in sw["lambdas"]:
            L.append(f"| {l['lambda']} | " + " | ".join(("u" if s is None else str(s)) + ("" if d == "visual" else "*")
                                                       for s, d in zip(l["labels"], l["decided_by"])) + f" | {l['total']} |")
    sp = X["sp4_revised"]
    L += ["", "Segments S1..S7 = G13..G19.", "", "## Replays on the frozen pilot (no model calls)", "",
          f"Revised SP4: added boundaries {sp['added_boundaries']}, dropped {sp['sp4_dropped']}; verified change per "
          f"edge {sp['verified_change']}. {sp['note']}.", "",
          "Segments: " + ", ".join(f"{s['segment']} ({s['key']}, {s['n_clips']} clips)" for s in sp["final"]), "",
          "Deterministic audit on the pilot's first-pass decode (lambda 0.5):", "", "| segment | flag | detail | re-check |",
          "|---|---|---|---|"]
    L += [f"| {f['segment']} | {f['type']} | {f['detail']} | {f['recheck_add'] or '-'} |" for f in X["deterministic_audit_on_pilot"]]
    L += ["", f"Wall time {man['wall_s']} s. Prompts: {', '.join(man['prompts'])}."]
    (out / "report.md").write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--pilot", default="v3_pilot")
    p.add_argument("--run", default="prompt_format_test")
    p.add_argument("--groups", default="13-19")
    p.add_argument("--report-only", action="store_true", help="rewrite report.md from the saved files")
    a = p.parse_args()
    if a.report_only:
        return write_report(Path(a.outputs) / a.case / "procedural_alignment" / a.run)
    t0 = time.time()
    base_dir = Path(a.outputs) / a.case / "procedural_alignment"
    pilot, out = base_dir / a.pilot, base_dir / a.run
    v = V3(a.case, a.outputs, a.run, tuple(int(x) for x in a.groups.split("-")), "v2", out_dir=out)
    A0, A1, rechecks = from_pilot(v, pilot)
    v.tpl.update({t: template(t) for t in METHODS.values()})
    segs = v.S5["initial"]
    names = [s["segment"] for s in segs]

    # ---- 1. prompting experiment
    rows = []
    for method in ("A", "B", "C"):
        for g, x, y in PAIRS:
            i = names.index(g)
            seg, info = segs[i], v.seg_info(segs[i])
            prev = v.seg_info(segs[i - 1])["codes"] if i else "outside the assessed window"
            nxt = v.seg_info(segs[i + 1])["codes"] if i + 1 < len(segs) else "outside the assessed window"
            base, store = v.pair_context(seg, info, prev, nxt)
            for p_, q in ((x, y), (y, x)):
                r = present(v, method, seg, base, store, p_, q)
                rows.append({"method": method, "segment": g, "pair": [x, y], "a": p_, "b": q, **r})
                print(f"{method} {g} {p_} vs {q}: {r['winner']}", flush=True)
    ref, ref_log = pilot_reference(v, A0, pilot)
    rows += ref
    mod_lines = {g: {e["line"] for c in s["clips"] for e in v.verified(c) if e["type"] in R.MOD}
                 for g, s in zip(names, segs)}
    for r in rows:
        r["disc"] = discriminative(r, mod_lines[r["segment"]])
    results = {}
    for m, tasks in (("A", {"prompt_test_absolute_compatibility"}), ("B", {"staged_pairwise_comparison"}), ("C", {"prompt_test_contrastive_compatibility"}), ("B_pilot", {"pilot"})):
        mr = [r for r in rows if r["method"] == m]
        pairs_out = []
        for g, x, y in PAIRS:
            rs = [r for r in mr if r["segment"] == g and r["pair"] == [x, y]]
            pairs_out.append({"segment": g, "pair": [x, y], "same_activity": bool(set(v.prof[x]["types"]) & set(v.prof[y]["types"])),
                              "winners": [r["winner"] for r in rs], "outcome": outcome(rs, x, y)})
        results[m] = {"summary": summarise(mr, pairs_out, v.log if m != "B_pilot" else ref_log, tasks), "pairs": pairs_out}
    results["B_pilot"]["summary"].update(json_first_try="n/a", retries="n/a")
    c_rows = [r for r in rows if r["method"] == "C" and r["valid"]]
    results["C"]["summary"]["model_vs_rule_winner_agree"] = f"{sum(r['raw_winner'] == r['rule_winner'] for r in c_rows)}/{len(c_rows)}"

    # ---- 2. decoder sweep and 3. replays (no model calls)
    A2 = [rechecks.get(x["segment"], x) for x in A1]
    sweeps = [sweep(v, A1, "pilot first pass (S6 final)"), sweep(v, A2, "with the pilot's audit re-check assessments")]
    D1 = v.decodes(A1)
    audit = R.audit_checks(A1, D1["soft_order"]["groups"], v.prof)
    for r in v.S4:                                   # SP4 replay: every split whose challenge stood is a candidate again
        if r["proposal"]["action"] == "split":
            r["applied"] = bool(r.get("challenge") and (r["challenge"].get("response") or {}).get("stands"))
            r.pop("not_applied_because", None)
    S5 = v.refine()
    replay = {"sp4_revised": {k: S5[k] for k in ("added_boundaries", "removed_boundaries", "sp4_dropped")} |
              {"final": [{"segment": s["segment"], "key": s["key"], "n_clips": len(s["clips"])} for s in S5["final"]],
               "verified_change": {e: v.verified_change(e) for e in sorted(r["edge"] for r in v.S4 if r.get("applied")
                                                                            or r["edge"] in S5["sp4_dropped"])},
               "note": "segmentation only: the new segments were not judged (that needs model calls)"},
              "deterministic_audit_on_pilot": audit}

    # ---- write and freeze
    st_dir = out / "state"
    write_json({"pairs": PAIRS, "presentations": rows}, st_dir / "presentations.json")
    write_json(sweeps, st_dir / "decoder_sweep.json")
    write_json(replay, st_dir / "replays.json")
    write_json(results, out / "prompt_metrics.json")
    man = {"case": a.case, "run": a.run, "pilot": str(pilot), "pairs": PAIRS, "lambdas": LAMBDAS,
           "prompts": {n: sha(PROMPTS / f"{n}.md") for n in ("staged_rules", *METHODS.values(), "compat_v1")},
           "model": v.llm.meta or "all responses from cache (model not loaded in this run)",
           "pilot_state_sha256": {q.name: sha(q) for q in sorted((pilot / "state").glob("*.json"))},
           "not_read": ["ground truth", "evaluation outputs", "Opus/Claude predictions", "images or video"],
           "evaluation": "none performed; every prediction file below was hashed before any evaluation",
           "wall_s": round(time.time() - t0, 1),
           "frozen_sha256": {q.name: sha(q) for q in [*sorted(st_dir.glob("*.json")), out / "prompt_metrics.json"]}}
    write_json(man, out / "manifest.json")
    write_report(out)
    print(json.dumps({m: r["summary"] for m, r in results.items()}, indent=1))


if __name__ == "__main__":
    main()
