"""Cached evidence for groups of micro-clips: observations rendered in time order, and numerical edge scores.

Nothing here runs a model. Observation records are read through alignment_reasoning's derived view
(records whose only error is a missing tissue_observable field are used with "unknown"; originals untouched).
"""
import csv
import json
from pathlib import Path

import numpy as np
from alignment_reasoning.evidence import claims_of, derive_records

MAX_CHARS = 36000          # rendered evidence per request (~9k tokens); larger groups are rendered more compactly
JUNCTION_S = 10.0          # neighbour comparison: raw observations up to this far from the junction on each side
TRUNC = 140                # per-field character cap at compaction level >= 1
CLAIM_KINDS = ("observed_changes", "persistent_structures", "action", "event_summary")


def pct_rank(x):
    """Within-case percentile rank in [0, 1]; NaN stays NaN."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    ok = ~np.isnan(x)
    if ok.sum() > 1:
        out[ok] = np.argsort(np.argsort(x[ok])) / (ok.sum() - 1)
    return out


def load(case, outputs="outputs", mc_run="v1"):
    o = Path(outputs) / case
    mc = o / "numerical_grouping" / mc_run
    index = json.load(open(mc / "microclip_index.json"))
    groupings = json.load(open(mc / "groupings.json"))
    obs_path = o / "qwen_descriptions" / "v1" / "observations.jsonl"
    recs = [json.loads(l) for l in open(obs_path)]
    usable, derived, unresolved = derive_records(recs)
    by_clip = {r["clip"]: r for r in usable}
    v = list(csv.DictReader(open(mc / "vjepa_edge_scores.csv")))
    d = list(csv.DictReader(open(mc / "dino_edge_scores.csv")))
    vk2 = np.array([float(r["k2"]) for r in v])
    anat = np.array([float(r["anatomy_residual"]) if r["anatomy_observable"] == "True" else np.nan for r in d])
    full = np.array([float(r["full_residual"]) if r["full_observable"] == "True" else np.nan for r in d])
    dres = np.where(np.isnan(anat), full, anat)
    vp, dp = pct_rank(vk2), pct_rank(-dres)
    edges = [{"edge": i, "vjepa_k2_pct": round(float(vp[i]), 3),
              "dino_change_pct": None if np.isnan(dp[i]) else round(float(dp[i]), 3),
              "vjepa_insufficient": v[i]["insufficient"] == "True",
              "dino_source": "anatomy" if not np.isnan(anat[i]) else "full" if not np.isnan(full[i]) else None,
              "dino_bridged": d[i]["anatomy_bridged"] == "True"} for i in range(len(v))]
    clips = index["clips"]
    fps = index["fps"]
    for c in clips:
        c["rec_start_s"], c["rec_end_s"] = c["recording_start_frame"] / fps, c["recording_end_frame"] / fps
    return {"case": case, "index": index, "clips": clips, "pos": {c["clip_id"]: i for i, c in enumerate(clips)},
            "obs": by_clip, "obs_line": {c["clip_id"]: c["observations"]["line"] for c in clips},
            "derived": derived, "unresolved": unresolved, "groupings": groupings, "edges": edges,
            "paths": {"index": mc / "microclip_index.json", "groupings": mc / "groupings.json",
                      "vjepa_edges": mc / "vjepa_edge_scores.csv", "dino_edges": mc / "dino_edge_scores.csv",
                      "observations": obs_path}}


def cut(s, level):
    s = "none" if s is None else str(s)
    return s if level == 0 or len(s) <= TRUNC else s[:TRUNC] + "..."


def instrument(ins):
    if not ins:
        return "none visible"
    return f"entry {ins.get('entry')}; interaction {ins.get('interaction_region')}" if isinstance(ins, dict) else str(ins)


def clip_block(ctx, clip_id, tag, t0, level, labels):
    """Lines for one clip. level 0 full; 1 truncated fields, no inferred explanations; 2 also first/last frame only."""
    c = ctx["clips"][ctx["pos"][clip_id]]
    head = f"Clip {tag} (t{c['rec_start_s'] - t0:+.1f} to {c['rec_end_s'] - t0:+.1f} s, {c['duration_s']:.1f} s)"
    rec = ctx["obs"].get(clip_id)
    if rec is None:
        return [head, "  no usable observations for this clip"]
    meta = {f["label"]: f for f in rec["frames"]}
    fo = rec["frame_observations"]
    if level >= 2 and len(fo) > 2:
        fo = [fo[0], fo[-1]]
    lines = [head]
    for f in fo:
        lab = f"{tag}.{f['label']}"
        labels[lab] = {"clip": clip_id, "frame_id": f["frame_id"], "source": f.get("source"),
                       "observation_line": ctx["obs_line"][clip_id], "time_s": f["surgery_time_s"]}
        flag = "" if meta[f["label"]]["usable"] else " [frame flagged dark/blurred]"
        lines.append(f"  {lab} t{f['surgery_time_s'] - t0:+.1f}s{flag}: tissue: {cut(f.get('tissue'), level)}; "
                     f"openings: {cut(f.get('cavities_openings'), level)}; instrument: {cut(instrument(f.get('instrument')), level)}; "
                     f"blood: {cut(f.get('blood'), level)}"
                     + (f"; visibility: {f.get('visibility')}" if level == 0 else "")
                     + f"; tissue observable: {f.get('tissue_observable')}; change from previous: "
                     f"{cut(f.get('change_from_previous'), level)}")
    kinds = CLAIM_KINDS + (() if level else ("possible_explanations",)) + ("uncertainty",)
    for x in sorted((x for x in claims_of(rec) if x["kind"] in kinds), key=lambda x: kinds.index(x["kind"])):
        name = {"possible_explanations": "INFERRED explanation", "event_summary": "clip summary"}.get(x["kind"], x["kind"])
        fr = ",".join(f"{tag}.{l}" for l in x["frames"])
        lines.append(f"  {name} ({fr}){' (weak)' if x['weak'] else ''}: {cut(x['text'], level)}")
    return lines


def render(ctx, clip_ids, t0, tags, max_chars=MAX_CHARS):
    """(text, label map, compaction level) for clips in time order; the least compact level that fits."""
    for level in (0, 1, 2):
        labels, lines = {}, []
        for cid, tag in zip(clip_ids, tags):
            lines += clip_block(ctx, cid, tag, t0, level, labels)
        text = "\n".join(lines)
        if len(text) <= max_chars:
            break
    return text, labels, level


def render_group(ctx, clip_ids, max_chars=MAX_CHARS):
    t0 = ctx["clips"][ctx["pos"][clip_ids[0]]]["rec_start_s"]
    return render(ctx, clip_ids, t0, [f"c{k}" for k in range(1, len(clip_ids) + 1)], max_chars)


def junction_clips(ctx, left, right, span=JUNCTION_S):
    """Last clips of the left group and first clips of the right group within span seconds of the junction (>= 1 each)."""
    t = ctx["clips"][ctx["pos"][right[0]]]["rec_start_s"]
    lo = [c for c in left if ctx["clips"][ctx["pos"][c]]["rec_end_s"] > t - span] or left[-1:]
    hi = [c for c in right if ctx["clips"][ctx["pos"][c]]["rec_start_s"] < t + span] or right[:1]
    return lo, hi, t


def render_junction(ctx, left, right, max_chars=MAX_CHARS // 2):
    lo, hi, t = junction_clips(ctx, left, right)
    tags = [f"a{k}" for k in range(len(left) - len(lo) + 1, len(left) + 1)] + [f"b{k}" for k in range(1, len(hi) + 1)]
    return render(ctx, lo + hi, t, tags, max_chars)


def edge_numerics(ctx, left, right):
    """Numerical evidence at the junction edge (between the last clip of left and the first of right)."""
    return ctx["edges"][ctx["pos"][left[-1]]]
