"""V3 deterministic rules (no model): clip evidence views, citation checks, step profiles, note-blind edge rules,
pairwise candidate shortlisting and aggregation, emissions, order-aware decoding and attribution.

Every parameter below is an a-priori default (qwen_orchestration_plan.md, sections 4-5), fixed before any
evaluation. Edge e is the cut between clip e and clip e+1 (0-based positions, as in semantic_refinement).
"""
import re

from alignment_reasoning.evidence import claims_of
from semantic_refinement.evidence import instrument as instrument_text

from . import align as AL

MOD = ("opening_appears", "opening_enlarged", "entry_into_opening", "separation", "displacement",
       "progressive_reduction", "fragmentation", "grasp_or_removal")
EVENTS = MOD + ("no_instrument_view", "contact_only", "bleeding_change", "withdrawal", "instrument_exchange",
                "view_change")
CONTINUE = ("same_target_same_activity", "both_inactive_same_view")
BOUNDARY = ("completion_then_new_target", "activity_type_change", "target_change")
GRADE_W = {"frame": 1.0, "clear": 1.0, "apparent": 0.7, "weak": 0.0, "uncertainty": 0.0}
RANK = {"uncertainty": -1, "weak": 0, "apparent": 1, "clear": 2, "frame": 3}
SUPPORT = ("frame", "clear", "apparent")          # grades that can carry a decision
BAND_L, BAND_H = 0.35, 0.75
K_SHORT, K_CAP, WINDOW = 3, 4, 2                  # shortlist size, cap with same-activity siblings, prior window
TAU = 0.1                                          # visual tie tolerance
THETA_NULL, NULL_ACTIVE = 0.3, -0.6                # unmatched emission: inactive and continuing neither neighbour / other
SKIP, BACK, POS = 0.15, 1.0, 0.25                  # order prior: per skipped step, backward move, per bin of distance
LAMBDA = 0.5
EDGE_FRAMES = 3
SUSTAIN_CLIPS = 2                                  # SP4: a target/activity change must hold for >= 2 clips per side
CHANGE = ("completion_then_new_target", "activity_type_change", "target_change")


# ---------------------------------------------------------------- JSON schema (the subset the V3 schemas use)
def schema_errors(obj, sch, root=None, path="$"):
    """List of (severity, message); severity 'soft' (extra key, over-long string) or 'fatal'."""
    root = root or sch
    if "$ref" in sch:
        sch = root["$defs"][sch["$ref"].rsplit("/", 1)[-1]]
    if "enum" in sch:
        return [] if obj in sch["enum"] else [("fatal", f"{path}: {obj!r} not allowed")]
    t, errs = sch.get("type"), []
    py = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int}.get(t)
    if py and (not isinstance(obj, py) or (t == "integer" and isinstance(obj, bool))):
        return [("fatal", f"{path}: expected {t}")]
    if t == "object":
        errs += [("fatal", f"{path}: missing {k}") for k in sch.get("required", []) if k not in obj]
        for k, v in obj.items():
            if k in sch.get("properties", {}):
                errs += schema_errors(v, sch["properties"][k], root, f"{path}.{k}")
            elif sch.get("additionalProperties") is False:
                errs.append(("soft", f"{path}: unexpected key {k}"))
    elif t == "array":
        if not sch.get("minItems", 0) <= len(obj) <= sch.get("maxItems", 10 ** 9):
            errs.append(("fatal", f"{path}: {len(obj)} items"))
        for i, x in enumerate(obj):
            errs += schema_errors(x, sch.get("items", {}), root, f"{path}[{i}]")
    elif t == "string":
        if len(obj) > sch.get("maxLength", 10 ** 9):
            errs.append(("soft", f"{path}: longer than {sch['maxLength']}"))
        if "pattern" in sch and not re.search(sch["pattern"], obj):
            errs.append(("fatal", f"{path}: does not match {sch['pattern']}"))
    elif t == "integer" and obj < sch.get("minimum", -10 ** 9):
        errs.append(("fatal", f"{path}: below minimum"))
    return errs


# ---------------------------------------------------------------- clip evidence store and views
def present(ins):
    """Instrument visible in a frame observation."""
    if not ins:
        return False
    vals = [ins.get("entry"), ins.get("interaction_region")] if isinstance(ins, dict) else [ins]
    txt = " ".join(str(v) for v in vals if v).lower()
    return bool(txt) and not re.search(r"not visible|none|no instrument|absent", txt)


def claim_grade(x):
    if x["weak"]:
        return "weak"
    if x["kind"] == "uncertainty":
        return "uncertainty"
    if x["kind"] == "action":
        return {"clear": "clear", "apparent": "apparent"}.get(x["text"].rsplit("(", 1)[-1].rstrip(")"), "weak")
    return "apparent" if x["kind"] == "event_summary" else "clear"


def clip_store(ctx, cid):
    """{label: line} for one clip. Labels clip_036.F2 (frames) and clip_036.L3 (claims). INFERRED explanations and the
    duplicated change_from_previous claims are not kept; everything else is, untruncated."""
    c, rec = ctx["clips"][ctx["pos"][cid]], ctx["obs"].get(cid)
    lines = {}
    if rec:
        usable = {f["label"]: f["usable"] for f in rec["frames"]}
        for f in rec["frame_observations"]:
            lines[f"{cid}.{f['label']}"] = {
                "kind": "frame", "grade": "frame", "frames": [f["label"]], "t": f["surgery_time_s"] - c["rec_start_s"],
                "instrument": present(f.get("instrument")), "usable": usable.get(f["label"], True),
                "text": f"tissue: {f.get('tissue')}; openings: {f.get('cavities_openings')}; instrument: "
                        f"{instrument_text(f.get('instrument'))}; blood: {f.get('blood')}; visibility: "
                        f"{f.get('visibility')}; change from previous: {f.get('change_from_previous')}"}
        n = 0
        for x in claims_of(rec):
            if x["kind"] in ("possible_explanations", "change_from_previous"):
                continue
            n += 1
            lines[f"{cid}.L{n}"] = {"kind": x["kind"], "grade": claim_grade(x), "frames": x["frames"], "text": x["text"]}
    frames = [l for l in lines.values() if l["kind"] == "frame"]
    return {"clip": cid, "duration_s": c["duration_s"], "lines": lines,
            "n_frames": len(frames), "n_instrument": sum(l["instrument"] for l in frames)}


KIND_NAME = {"observed_changes": "observed change", "persistent_structures": "persistent structure",
             "action": "action", "event_summary": "clip summary", "uncertainty": "uncertainty"}


def render_line(lab, l):
    if l["kind"] == "frame":
        flag = "" if l["usable"] else " [frame flagged dark/blurred]"
        return f"  {lab} (t+{l['t']:.1f} s){flag}: {l['text']}"
    return f"  {lab} {KIND_NAME[l['kind']]} [{','.join(l['frames'])}]{' (weak)' if l['grade'] == 'weak' else ''}: {l['text']}"


def render_clip(store, frames=None, kinds=None):
    """frames: None (all) or ('first'|'last', n); kinds: claim kinds to include (None = all)."""
    fl = [k for k, l in store["lines"].items() if l["kind"] == "frame"]
    if frames:
        fl = fl[:frames[1]] if frames[0] == "first" else fl[-frames[1]:]
    cl = [k for k, l in store["lines"].items() if l["kind"] != "frame" and (kinds is None or l["kind"] in kinds)]
    head = f"[{store['clip']}] {store['duration_s']:.1f} s | instrument in {store['n_instrument']}/{store['n_frames']} frames"
    if not store["lines"]:
        return head + "\n  no usable observations for this clip", []
    return "\n".join([head] + [render_line(k, store["lines"][k]) for k in fl + cl]), fl + cl


# ---------------------------------------------------------------- citations
def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def quote_match(quote, text):
    """'exact' (normalised substring), 'near' (>= 80% of >= 2 quote words occur in the line) or 'none'."""
    q, t = norm(quote), norm(text)
    if not q:
        return "none"
    if q in t:
        return "exact"
    qw, tw = q.split(), set(t.split())
    return "near" if len(qw) >= 2 and sum(w in tw for w in qw) / len(qw) >= 0.8 else "none"


def check_citation(labels, quote, lines, prompt):
    """A label is valid if it exists in `lines` and is printed in the prompt. The quote must match a valid cited line;
    the citation's grade is that line's grade (exact matches preferred, then the best grade). match: exact | near |
    wrong_label (the quote is from another printed line: invalid, recorded with that line in found_in) | none."""
    labels = [labels] if isinstance(labels, str) else list(labels or [])
    ok = [l for l in labels if isinstance(l, str) and l in lines and l in prompt]
    hits = [(quote_match(quote, lines[l]["text"]), lines[l]["grade"], l) for l in ok]
    hits = sorted((h for h in hits if h[0] != "none"), key=lambda h: (h[0] == "exact", RANK[h[1]]), reverse=True)
    out = {"labels_valid": ok, "labels_invalid": [l for l in labels if l not in ok],
           "match": hits[0][0] if hits else "none", "grade": hits[0][1] if hits else None,
           "line": hits[0][2] if hits else None}
    if not hits:
        other = [l for l in lines if l not in ok and l in prompt and quote_match(quote, lines[l]["text"]) == "exact"]
        if other:
            out["match"], out["found_in"] = "wrong_label", other[0]
    return out


def cited(c):
    """A citation that counts: a valid printed label whose line contains the quote."""
    return c["match"] in ("exact", "near")


# ---------------------------------------------------------------- step profiles (deterministic; plan A9 path)
LEXICON = [
    (r"\bdivid|disarticulat|bisect|incis|separat|\bcut\b", ("separation",)),
    (r"enlarg|widen", ("opening_enlarged",)),
    (r"\bopen|perforat", ("opening_appears", "opening_enlarged", "entry_into_opening")),
    (r"resect|remov|reduc", ("progressive_reduction", "grasp_or_removal", "fragmentation")),
    (r"outfractur|displac|detach|taken lateral|moved lateral", ("displacement",)),
]
STOP = {"the", "of", "and", "a", "an", "its", "to", "from", "with", "in", "at", "on", "was", "were", "is", "as",
        "written", "presumed", "not", "documented", "", "or", "into", "by", "for"}
KEEP = {"opening", "opened", "open", "large", "remaining", "portion", "natural", "followed"}


def profiles(steps):
    """{step_id: profile} from steps_reviewed: observability, expected event types (lexicon over the expected change
    and actions) and an anatomy-masked rendering. Masked words are every word of any step's name, target, spatial
    details and instruments (the note's own vocabulary; no outside list)."""
    vocab = set()
    for s in steps:
        for t in [s["step_name"], s["anatomical_target"], *s.get("spatial_details", []), *s.get("instruments", [])]:
            vocab |= set(re.findall(r"[a-z]+", t.lower()))
    vocab -= STOP | KEEP

    def mask(t):
        t = re.sub(r"[A-Za-z]+", lambda m: "[x]" if m.group(0).lower() in vocab else m.group(0), t)
        t = re.sub(r"\[x\](?:[\s,']+(?:(?:of|the|and|its|to|from|with|a|an)\s+)*\[x\])+", "[x]", t)
        return t.replace("[x]", "[structure]")

    out = {}
    for s in steps:
        change, acts = s["expected_anatomical_change"], "; ".join(s["actions"])
        documented = not change.lower().startswith("not documented")
        types = sorted({x for rx, ts in LEXICON if re.search(rx, (change + " " + acts if documented else "").lower())
                        for x in ts}, key=MOD.index)
        obs = "not_documented" if not documented else ("observable" if types else "not_observable")
        text = (f"expected change: {mask(change) if documented else 'not documented'}; actions: {mask(acts)}; "
                f"expected event types: {', '.join(types) or 'none'}; observability: {obs}")
        out[s["step_id"]] = {"step_id": s["step_id"], "observability": obs, "types": types, "text": text,
                             "identity_cues": [s["anatomical_target"], *s.get("instruments", []),
                                               *s.get("spatial_details", [])]}
    return out


# ---------------------------------------------------------------- numbers and note-blind edge rules
def band(v):
    return "L" if v < BAND_L else "H" if v >= BAND_H else "M"


def edge_numbers(e):
    m = {"value": e["vjepa_k2_pct"], "reliability": "few_samples" if e["vjepa_insufficient"] else "ok"}
    d = {"value": e["dino_change_pct"],
         "reliability": "unavailable" if e["dino_change_pct"] is None else
         "several_clips_apart" if e["dino_bridged"] else "ok"}
    for x in (m, d):
        x["band"] = band(x["value"]) if x["reliability"] == "ok" else None
    return {"motion": m, "appearance": d}


def numbers_text(n):
    def one(name, x):
        if x["value"] is None:
            return f"{name}: unavailable"
        return f"{name}: {x['value']:.0%}" + ("" if x["reliability"] == "ok" else f" ({x['reliability'].replace('_', ' ')}; unreliable)")
    return one("motion-feature change", n["motion"]) + "\n" + one("anatomy-appearance change", n["appearance"])


def propose_edge(kind, scr, ev, nums, facts):
    """Proposed action for one edge from its validated S4 screen (plan 5.4).

    kind 'junction' (current group boundary: merge review) or 'internal' (split review); ev: validated citations;
    facts: left/right_shown_instr, left/right_absent_all, left/right_has_mod (verified modification events), eligible.
    Returns {'action': 'merge'|'split'|'none', 'rule', 'reason', 'dissent'}. A change still needs the S4b challenge."""
    hi = all(x["band"] == "H" for x in nums.values())
    lo = all(x["band"] == "L" for x in nums.values())
    ok = {s: any(e["side"] == s and cited(e) and e["grade"] in SUPPORT for e in ev) for s in ("left", "right")}
    both = {s: any(e["side"] == s and cited(e) for e in ev) for s in ("left", "right")}
    v = scr["verdict"] if scr else "insufficient_evidence"
    none = lambda rule, why: {"action": "none", "rule": rule, "reason": why, "dissent": False}
    if kind == "internal" and not facts["eligible"]:
        return none("ineligible", "no_activity_either_side")
    if kind == "junction":
        if v not in CONTINUE:
            return none("keep", v)
        if not (ok["left"] and ok["right"]):
            return none("MG3", "no verified non-weak citation on both sides")
        if v == "same_target_same_activity" and not scr["same_target"]:
            return none("MG3", "same target not shown")
        if scr["confidence"] == "low":
            return none("conf", "low confidence")
        return {"action": "merge", "rule": "MG2" if hi else "MG1", "reason": v, "dissent": hi}
    if v in BOUNDARY:
        if not (both["left"] and both["right"] and (ok["left"] or ok["right"])):
            return none("SP1", "no verified citation on both sides (one non-weak)")
        if scr["confidence"] == "low":
            return none("conf", "low confidence")
        return {"action": "split", "rule": "SP3" if lo else "SP1", "reason": v, "dissent": lo}
    if v == "instrument_presence_change":
        if (facts["left_has_mod"] and facts["right_absent_all"]) or (facts["right_has_mod"] and facts["left_absent_all"]):
            return {"action": "split", "rule": "SP1-ipc", "reason": v, "dissent": lo}
        return none("SP1-ipc", "presence change without a verified modification beside a fully inactive clip")
    return none("SP2" if v not in CONTINUE else "continue", v)


def v6_check(scr, facts):
    """Deterministic facts override the screen's verdict (V6). Returns (verdict, note or None)."""
    v = scr["verdict"]
    if v == "both_inactive_same_view" and (facts["left_shown_instr"] or facts["right_shown_instr"]):
        return "insufficient_evidence", "both_inactive claimed but an instrument is visible in the shown frames"
    if v == "instrument_presence_change" and facts["left_shown_instr"] == facts["right_shown_instr"]:
        return "insufficient_evidence", "presence change claimed but presence is the same on both sides"
    return v, None


def segments_from(clips, bounds):
    """Split the ordered clip list at edges in `bounds` (edge e = after clip position e)."""
    out, cur = [], []
    for c in clips:
        cur.append(c)
        if c["pos"] in bounds:
            out.append(cur)
            cur = []
    return out + ([cur] if cur else [])


def name_segments(segs, group_of, group_split):
    """G14+G15 for merged groups, G19a/G19b for split parts."""
    part = {}
    names = []
    for s in segs:
        bits = []
        for g in dict.fromkeys(group_of[c["clip_id"]] for c in s):
            if group_split.get(g):
                part[g] = part.get(g, 0) + 1
                bits.append(f"{g}{chr(96 + part[g])}")
            else:
                bits.append(g)
        names.append("+".join(bits))
    return names


# ---------------------------------------------------------------- candidates, aggregation, emissions
def match_scores(events, prof):
    """m(s, j): weighted share of the segment's verified modification events whose type step j expects."""
    mods = [e for e in events if e["type"] in MOD]
    tot = sum(GRADE_W[e["grade"]] for e in mods)
    return {j: (sum(GRADE_W[e["grade"]] for e in mods if e["type"] in p["types"]) / tot if tot else 0.0)
            for j, p in prof.items()}


def prior_step(mid_frac, K):
    return min(K, int(mid_frac * K) + 1)


def shortlist(m, prior, K, k=K_SHORT, cap=K_CAP, window=WINDOW):
    """Candidates from the prior window, ranked by match then distance from the prior; tied same-activity
    siblings at the cut-off are kept together (up to cap); the prior step is always included."""
    W = sorted(range(max(1, prior - window), min(K, prior + window) + 1), key=lambda j: (-m[j], abs(j - prior), j))
    C = W[:k]
    for j in W[k:]:
        if len(C) < cap and m[j] > 0 and m[j] == m[C[-1]]:
            C.append(j)
    if prior not in C:
        C = C[:cap - 1] + [prior] if len(C) >= cap else C + [prior]
    return sorted(C)


PTS = {"1": (1.0, 0.0), "2": (0.0, 1.0), "tie": (0.5, 0.5), "neither": (0.0, 0.0)}


def aggregate(cands, results):
    """Win rates from presentations {'a' (option 1), 'b', 'winner' or None if invalid}; both orders averaged, so a
    flipped preference becomes 0.5/0.5. Counts flips (and which position they favoured), consistent strict
    winners, ties, neithers and 3-cycles."""
    pts, pair = {j: [] for j in cands}, {}
    for r in results:
        if r["winner"] is None:
            continue
        x, y = PTS[r["winner"]]
        pts[r["a"]].append(x)
        pts[r["b"]].append(y)
        pair.setdefault(tuple(sorted((r["a"], r["b"]))), []).append(r)
    d = {"flips": 0, "flip_first": 0, "flip_second": 0, "consistent": 0, "ties": 0, "neither": 0, "single": 0}
    beats = set()
    for (a, b), rs in pair.items():
        if len(rs) < 2:
            d["single"] += 1
        win = [(r["a"] if r["winner"] == "1" else r["b"]) for r in rs if r["winner"] in ("1", "2")]
        if len(rs) == 2 and len(win) == 2:
            if win[0] != win[1]:
                d["flips"] += 1
                d["flip_first"] += all(r["winner"] == "1" for r in rs)
                d["flip_second"] += all(r["winner"] == "2" for r in rs)
            else:
                d["consistent"] += 1
                beats.add((win[0], b if win[0] == a else a))
        d["ties"] += sum(r["winner"] == "tie" for r in rs)
        d["neither"] += sum(r["winner"] == "neither" for r in rs)
    d["cycles"] = sum(1 for x in cands for y in cands for z in cands
                      if x < y and x < z and y != z and {(x, y), (y, z), (z, x)} <= beats)
    w = {j: (sum(v) / len(v) if v else None) for j, v in pts.items()}
    return w, d


def emissions(m, w, cands, K, inactive_discontinuous):
    """V(s, j) = 0.5 m + (w - 0.5) for shortlisted steps (w unknown: 0.5); steps never shortlisted count as having
    lost every comparison (w = 0). V(s, None) = THETA_NULL for an inactive segment continuing neither neighbour."""
    V = {}
    for j in range(1, K + 1):
        wj = (0.5 if w.get(j) is None else w[j]) if j in cands else 0.0
        V[j] = round(0.5 * m[j] + wj - 0.5, 4)
    V[None] = THETA_NULL if inactive_discontinuous else NULL_ACTIVE
    return V


def order_prior(mid_frac, K):
    """O(s, j) = -POS x distance (in step bins) between the segment midpoint and step j's equal-duration bin."""
    return {j: round(-POS * abs(mid_frac * K - (j - 0.5)), 4) for j in range(1, K + 1)}


def decode(Vs, Os, K, lam=LAMBDA, free_start=False):
    """Flexible soft-order Viterbi on V + lam * O (lam = 0: visual only, no transition costs)."""
    E = [{**{j: V[j] + lam * O[j] for j in range(1, K + 1)}, None: V[None]} for V, O in zip(Vs, Os)]
    labels, total, _ = AL.align(E, set(range(1, K + 1)), skip=lam * SKIP, back=lam * BACK, free_start=free_start)
    return labels, round(total, 4)


def decode_fixed(Vs, Os, K, lam=LAMBDA):
    """Exactly K contiguous runs in note order on V + lam * O; None if fewer segments than steps."""
    labels, total = AL.align_fixed([{j: V[j] + lam * O[j] for j in range(1, K + 1)} for V, O in zip(Vs, Os)],
                                   set(range(1, K + 1)))
    return labels, (None if total is None else round(total, 4))


def order_only(mids, K):
    """Baseline B0: each segment takes the step whose equal-duration bin holds its midpoint."""
    return [prior_step(f, K) for f in mids]


def attribute(V, final, tau=TAU):
    """decided_by: visual (final is the unique visual best within tau), order_tiebreak (final among several
    visual ties) or order_override (final outside the ties); visual_best is None unless unique (visual_ties lists the
    tied options, None = unmatched); visual_margin = V(best) - V(final); runner_up_gap = V(final) - best other V."""
    best = max(V.values())
    ties = [l for l in V if V[l] >= best - tau]
    how = ("visual" if len(ties) == 1 else "order_tiebreak") if final in ties else "order_override"
    return {"decided_by": how, "visual_best": ties[0] if len(ties) == 1 else None, "visual_ties": ties,
            "visual_margin": round(best - V[final], 4),
            "runner_up_gap": round(V[final] - max(v for l, v in V.items() if l != final), 4)}


def audit_checks(A, rows, prof, tau=TAU):
    """S8 (deterministic): ambiguity and consistency flags over one decoded sequence. Only an untested label triggers
    a re-check (its step joins the shortlist). Unmatched note steps are listed by the decoder and never acted on:
    no boundary is ever changed to make room for a step."""
    flags, prev, last = [], None, {}
    for i, (a, g) in enumerate(zip(A, rows)):
        lab = g["step"]
        f = lambda kind, detail, add=None: flags.append({"segment": a["segment"], "type": kind, "detail": detail,
                                                         "recheck_add": add})
        if lab is not None and lab not in a["candidates"]:
            f("untested_label", f"step {lab} was never compared for this segment", lab)
        if g["decided_by"] == "order_override":
            f("order_override", f"visual best {g['visual_best']} lost to the note-order prior (visual margin {g['visual_margin']})")
        elif g["decided_by"] == "order_tiebreak":
            f("no_visual_preference", f"{len(g['visual_ties'])} options within {tau} of the best; note order chose")
        elif g["runner_up_gap"] < 2 * tau:
            f("weak_margin", f"label leads the runner-up by {g['runner_up_gap']}")
        d = a["diagnostics"]
        if d["flips"] or d["cycles"]:
            f("inconsistent_preferences", f"{d['flips']} order flips, {d['cycles']} preference cycles")
        if lab is not None and prof[lab]["observability"] != "observable":
            f("unobservable_label", f"step {lab} is {prof[lab]['observability']}")
        if lab is not None and prev is not None and lab < prev:
            f("backward_transition", f"step {prev} -> {lab}")
        if lab is not None and lab in last and last[lab] != i - 1:
            f("revisit", f"step {lab} also labels {A[last[lab]]['segment']} with another step in between")
        if lab is not None:
            prev, last[lab] = lab, i
    return flags
