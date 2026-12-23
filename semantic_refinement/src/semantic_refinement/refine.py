"""Validation of model responses and the merge/split rules. Pure Python; no model, no file access.

Groups are lists of consecutive clip ids; edge e is the junction between clip e and clip e+1.
"""
import re

SUFFICIENCY = ("none", "limited", "moderate", "strong")
ACTIONABLE = ("moderate", "strong")
# A merge or split needs at least one of these; instrument exchange, viewpoint, wording or numbers alone never suffice.
SEMANTIC_BASIS = {"target", "activity type", "activity region", "anatomical state"}
TERNARY = ("yes", "no", "unclear")


def check_signature(obj, n_clips):
    """(record, errors). record has 'signature' and 'consistency' (normalised), or None if unusable."""
    if not isinstance(obj, dict) or not isinstance(obj.get("signature"), dict) or not isinstance(obj.get("consistency"), dict):
        return None, ["response lacks 'signature' and 'consistency' objects"]
    errors, c = [], dict(obj["consistency"])
    if c.get("decision") not in ("retain", "split", "uncertain"):
        errors.append(f"decision {c.get('decision')!r} invalid; set to 'uncertain'")
        c["decision"] = "uncertain"
    if c.get("evidence") not in SUFFICIENCY:
        errors.append(f"evidence {c.get('evidence')!r} invalid; set to 'none'")
        c["evidence"] = "none"
    for k in ("same_structure_focus", "locations_consistent", "evolution_consistent", "multiple_interventions"):
        if c.get(k) not in TERNARY:
            errors.append(f"{k} {c.get(k)!r} invalid; set to 'unclear'")
            c[k] = "unclear"
    offs = []
    for s in c.get("split_before") or []:
        m = re.fullmatch(r"c(\d+)", str(s).strip())
        if m and 2 <= int(m.group(1)) <= n_clips:
            offs.append(int(m.group(1)) - 1)              # clip offset within the group that starts a new group
        else:
            errors.append(f"split_before {s!r} is not a clip c2..c{n_clips}; ignored")
    c["split_offsets"] = sorted(set(offs))
    c["split_basis"] = [b for b in c.get("split_basis") or [] if isinstance(b, str)]
    return {"signature": obj["signature"], "consistency": c}, errors


def check_compare(obj):
    if not isinstance(obj, dict) or obj.get("relation") not in ("continuation", "distinct", "insufficient"):
        return None, ["response lacks a valid 'relation'"]
    errors, r = [], dict(obj)
    if r.get("evidence") not in SUFFICIENCY:
        errors.append(f"evidence {r.get('evidence')!r} invalid; set to 'none'")
        r["evidence"] = "none"
    r["basis"] = [b for b in r.get("basis") or [] if isinstance(b, str)]
    return r, errors


def split_proposal(rec):
    """(offsets, why-not). Offsets are applied only for a split decision with actionable, semantic evidence."""
    if rec is None:
        return [], "no valid signature response"
    c = rec["consistency"]
    if c["decision"] != "split":
        return [], f"decision {c['decision']}"
    if not c["split_offsets"]:
        return [], "split proposed without a valid clip position"
    if c["evidence"] not in ACTIONABLE:
        return [], f"evidence {c['evidence']}"
    if not SEMANTIC_BASIS & set(c["split_basis"]):
        return [], f"basis {c['split_basis']} has no semantic element"
    return c["split_offsets"], None


def merge_proposal(cmp):
    """(merge?, why-not)."""
    if cmp is None:
        return False, "no valid comparison response"
    if cmp["relation"] != "continuation":
        return False, f"relation {cmp['relation']}"
    if cmp["evidence"] not in ACTIONABLE:
        return False, f"evidence {cmp['evidence']}"
    if not SEMANTIC_BASIS & set(cmp["basis"]):
        return False, f"basis {cmp['basis']} has no semantic element"
    return True, None


def edges_of(groups, pos):
    """Boundary edges of a grouping: the global edge after the last clip of every group but the last."""
    return [pos[g[-1]] for g in groups[:-1]]


def apply(groups, splits, merges, pos, locked):
    """New groups after splits {group i: [offsets]} and merges [i] (group i with i+1).

    Groups split in this round take no part in merges; an edge revised once (locked) is never revised back.
    Returns (groups, applied [(kind, edge, group indices)], blocked [(kind, edge, reason)]).
    """
    applied, blocked, cut = [], [], set()
    for i, offs in splits.items():
        for o in offs:
            e = pos[groups[i][o - 1]]
            if e in locked:
                blocked.append(("split", e, "edge was merged in an earlier iteration"))
            else:
                cut.add(e)
                applied.append(("split", e, [i]))
    split_groups = {g[0] for _, _, g in applied}
    join = set()
    for i in merges:
        e = pos[groups[i][-1]]
        if i in split_groups or i + 1 in split_groups:
            blocked.append(("merge", e, "a neighbour is split in this iteration"))
        elif e in locked:
            blocked.append(("merge", e, "edge was created by a split in an earlier iteration"))
        else:
            join.add(e)
            applied.append(("merge", e, [i, i + 1]))
    clips = [c for g in groups for c in g]
    bounds = (set(edges_of(groups, pos)) | cut) - join
    out, cur = [], []
    for c in clips:
        cur.append(c)
        if pos[c] in bounds:
            out.append(cur)
            cur = []
    out.append(cur)
    locked |= cut | join
    return out, applied, blocked
