"""Compatibility validation, soft-order sequential alignment and note-guided refinement rules. Pure Python.

Groups are lists of consecutive clip ids; edge e is the junction between clip e and clip e+1 (as in semantic_refinement).
All parameters are fixed a priori (before any evaluation of this stage) and are the same for every configuration.
"""
import re

SCORE = {"compatible": 2.0, "partial": 1.0, "unclear": 0.0, "incompatible": -2.0}   # unclear = missing evidence: neutral
NULL_SCORE = 0.5       # a group stays unmatched unless some step has at least partial, uncontradicted support
SKIP_COST = 0.25       # per documented step skipped when moving forward (unmatched steps are cheap)
BACK_COST = 1.0        # moving to an earlier step (revisit): only a "compatible" group beats staying unmatched
AMBIGUITY = 1.0        # alternatives whose best total score is within this margin of the optimum are reported
SUFFICIENT = ("moderate", "strong")
SEMANTIC_BASIS = {"target", "activity type", "activity region", "anatomical state"}
LEVELS = ("none", "limited", "moderate", "strong")


def check_compat(obj, steps):
    """(assessments {step: {...}}, errors). Steps absent from the response are 'unclear'.

    compatible/partial need observed support and incompatible needs an observed contradiction; otherwise 'unclear'
    (so missing evidence never counts against a step)."""
    if not isinstance(obj, dict) or not isinstance(obj.get("assessments"), list):
        return None, ["response lacks an 'assessments' list"]
    out, errors = {}, []
    for a in obj["assessments"]:
        try:
            s = int(a.get("step"))
        except (TypeError, ValueError, AttributeError):
            errors.append(f"assessment {a!r:.60} has no valid step; ignored")
            continue
        if s not in steps or s in out:
            errors.append(f"step {s} unknown or repeated; ignored")
            continue
        lst = lambda k: [str(x) for x in a.get(k) or [] if str(x).strip()]
        r = {"compatibility": a.get("compatibility"), "support": lst("support"), "contradict": lst("contradict"),
             "missing": lst("missing"), "alternatives": sorted({int(x) for x in a.get("alternatives") or []
                                                                 if str(x).isdigit() and int(x) in steps and int(x) != s}),
             "uncertainty": str(a.get("uncertainty") or "")}
        c = r["compatibility"]
        if c not in ("compatible", "partial", "incompatible"):
            errors.append(f"step {s}: compatibility {c!r} invalid; set to unclear")
            r["compatibility"] = "unclear"
        elif c in ("compatible", "partial") and not r["support"]:
            errors.append(f"step {s}: {c} without observed support; set to unclear")
            r["compatibility"] = "unclear"
        elif c == "incompatible" and not r["contradict"]:
            errors.append(f"step {s}: incompatible without an observed contradiction; set to unclear")
            r["compatibility"] = "unclear"
        r["score"] = SCORE[r["compatibility"]]
        out[s] = r
    return out, errors


def emissions(assessments, steps):
    return {s: (assessments or {}).get(s, {}).get("score", 0.0) for s in steps}


def trans(m, b, skip=SKIP_COST, back=BACK_COST):
    """Order prior from last matched step m (0 = none yet) to step b."""
    if b >= m:
        return -skip * max(0, b - m - 1)
    return -back


def align(E, steps, null=NULL_SCORE, skip=SKIP_COST, back=BACK_COST, free_start=False):
    """Soft-order Viterbi. E: list (per group, chronological) of {step: emission}; an optional key None overrides the
    unmatched score `null` for that group. free_start: the sequence may begin after any step (a window of a video).

    Labels are a step or None (unmatched). State = last matched step. Consecutive groups may share a step, steps may
    be skipped or revisited. Returns (labels, total, per-group {label: best total with that label forced})."""
    steps = sorted(steps)
    states = [0] + steps
    NEG = float("-inf")
    n = len(E)

    def moves(m, e):
        yield None, m, e.get(None, null)
        for b in steps:
            yield b, b, trans(m, b, skip, back) + e[b]

    fwd = [{m: (0.0 if m == 0 or free_start else NEG) for m in states}]
    for e in E:
        nxt = {m: NEG for m in states}
        for m, v in fwd[-1].items():
            if v == NEG:
                continue
            for _, m2, w in moves(m, e):
                nxt[m2] = max(nxt[m2], v + w)
        fwd.append(nxt)
    bwd = [None] * (n + 1)
    bwd[n] = {m: 0.0 for m in states}
    for i in range(n - 1, -1, -1):
        bwd[i] = {m: max(w + bwd[i + 1][m2] for _, m2, w in moves(m, E[i])) for m in states}
    total = max(fwd[n].values())
    forced = []
    for i in range(n):
        best = {}
        for m, v in fwd[i].items():
            if v == NEG:
                continue
            for lab, m2, w in moves(m, E[i]):
                best[lab] = max(best.get(lab, NEG), v + w + bwd[i + 1][m2])
        forced.append(best)
    labels = []                                 # decode: earliest-step / unmatched tie-breaks are deterministic
    m = next(m for m in states if fwd[0][m] != NEG and abs(fwd[0][m] + bwd[0][m] - total) < 1e-9)
    for i in range(n):
        v = fwd[i][m]
        for lab, m2, w in moves(m, E[i]):
            if abs(v + w + bwd[i + 1][m2] - total) < 1e-9:
                labels.append(lab)
                m = m2
                break
    return labels, total, forced


def align_fixed(E, steps):
    """Exactly one contiguous, non-empty run of groups per step, in note order (no unmatched groups or steps).

    Maximises the summed emissions. Returns (labels, total), or (None, None) when there are fewer groups than steps."""
    steps, n = sorted(steps), len(E)
    K, NEG = len(steps), float("-inf")
    if n < K:
        return None, None
    V, B = [[NEG] * K for _ in range(n)], [[0] * K for _ in range(n)]
    V[0][0] = E[0][steps[0]]
    for i in range(1, n):
        for j in range(K):
            stay, adv = V[i - 1][j], V[i - 1][j - 1] if j else NEG
            B[i][j] = j if stay >= adv else j - 1
            V[i][j] = max(stay, adv) + E[i][steps[j]]
    labels, j = [], K - 1
    for i in range(n - 1, -1, -1):
        labels.append(steps[j])
        j = B[i][j]
    return labels[::-1], V[n - 1][K - 1]


def alignment_doc(groups, E, steps, gkey):
    labels, total, forced = align(E, steps)
    rows = []
    for g, lab, f, e in zip(groups, labels, forced, E):
        alts = sorted((k for k, v in f.items() if k != lab and total - v <= AMBIGUITY), key=lambda k: (-f[k], k is None, k or 0))
        rows.append({"group": gkey(g), "step": lab, "emission": e.get(lab, 0.0) if lab else NULL_SCORE,
                     "alternatives": [{"step": k, "deficit": round(total - f[k], 3)} for k in alts],
                     "ambiguous": bool(alts)})
    used = {r["step"] for r in rows if r["step"]}
    return {"total_score": round(total, 3), "groups": rows,
            "unmatched_groups": [r["group"] for r in rows if r["step"] is None],
            "unmatched_steps": [s for s in sorted(steps) if s not in used]}


def merge_candidates(rows, assessments):
    """Adjacent pairs (i, step) where both groups have the same assigned step, or one is unmatched and rates that step
    at least partial. A shared label only nominates the pair; the merge needs observed continuation (merge_ok)."""
    out = []
    for i in range(len(rows) - 1):
        a, b = rows[i]["step"], rows[i + 1]["step"]
        if a and a == b:
            out.append((i, a))
        elif bool(a) != bool(b):
            s, other = (a, i + 1) if a else (b, i)
            if (assessments[other] or {}).get(s, {}).get("score", 0) >= 1:
                out.append((i, s))
    return out


def split_candidates(groups, assessments, max_steps=3):
    """(i, steps) for multi-clip groups rating >= 2 distinct steps at least partial (the most supported first)."""
    out = []
    for i, (g, a) in enumerate(zip(groups, assessments)):
        good = sorted((s for s, r in (a or {}).items() if r["score"] >= 1), key=lambda s: (-a[s]["score"], s))
        if len(g) > 1 and len(good) > 1:
            out.append((i, sorted(good[:max_steps])))
    return out


def side_labels(labels, prefix):
    return [x for x in labels if isinstance(x, str) and re.fullmatch(rf"{prefix}\d+\.F\d+", x.strip())]


def merge_ok(r, known):
    """(ok, why-not) for a merge_v1 response; `known` are the junction frame labels actually shown."""
    if not isinstance(r, dict) or r.get("relation") not in ("continuation", "distinct", "insufficient"):
        return False, "no valid response"
    if r["relation"] != "continuation":
        return False, f"relation {r['relation']}"
    if r.get("evidence") not in SUFFICIENT:
        return False, f"evidence {r.get('evidence')}"
    if not SEMANTIC_BASIS & set(r.get("basis") or []):
        return False, f"basis {r.get('basis')} has no semantic element"
    fr = [x for x in r.get("frames") or [] if isinstance(x, str) and x in known]
    if not side_labels(fr, "a") or not side_labels(fr, "b"):
        return False, "no observed frame cited on both sides of the junction"
    return True, None


def split_ok(r, n_clips, known):
    """(offsets, why-not) for a split_v1 response. Each split needs cited observed frames before and after its edge."""
    if not isinstance(r, dict) or r.get("decision") not in ("split", "retain", "uncertain"):
        return [], "no valid response"
    if r["decision"] != "split":
        return [], f"decision {r['decision']}"
    if r.get("evidence") not in SUFFICIENT:
        return [], f"evidence {r.get('evidence')}"
    if not SEMANTIC_BASIS & set(r.get("basis") or []):
        return [], f"basis {r.get('basis')} has no semantic element"
    clip = lambda lab: int(re.match(r"c(\d+)", lab).group(1))
    before = [clip(x) for x in side_labels(r.get("before") or [], "c") if x in known]
    after = [clip(x) for x in side_labels(r.get("after") or [], "c") if x in known]
    offs = []
    for s in r.get("split_before") or []:
        m = re.fullmatch(r"c(\d+)", str(s).strip())
        if not (m and 2 <= int(m.group(1)) <= n_clips):
            continue
        k = int(m.group(1))
        if any(c < k for c in before) and any(c >= k for c in after):
            offs.append(k - 1)
    if not offs:
        return [], "no valid clip position with cited frames on both sides"
    return sorted(set(offs)), None


def apply(groups, splits, merges, pos):
    """One refinement round: splits {group i: [offsets]}, merges [pair i] (chains allowed). A group split in this round
    takes no part in merges. Returns (groups, applied [(kind, edge, group indices)], blocked [(kind, edge, reason)])."""
    applied, blocked, cut, join = [], [], set(), set()
    for i, offs in sorted(splits.items()):
        for o in offs:
            e = pos[groups[i][o - 1]]
            cut.add(e)
            applied.append(("split", e, [i]))
    for i in merges:
        e = pos[groups[i][-1]]
        if i in splits or i + 1 in splits:
            blocked.append(("merge", e, "a neighbour is split in this round"))
        else:
            join.add(e)
            applied.append(("merge", e, [i, i + 1]))
    bounds = ({pos[g[-1]] for g in groups[:-1]} | cut) - join
    out, cur = [], []
    for c in (c for g in groups for c in g):
        cur.append(c)
        if pos[c] in bounds:
            out.append(cur)
            cur = []
    out.append(cur)
    return out, applied, blocked
