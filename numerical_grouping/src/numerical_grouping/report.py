"""Figures and report.html for one grouping run (no annotations anywhere)."""
import html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .group import BOUNDARY  # noqa: E402
from .scores import CONTEXT_CLIPS, CONTEXT_SECONDS, VJEPA_WINDOW_S  # noqa: E402

COLORS = ["#4C78A8", "#F58518"]


def _edges_bg(ax, times, total):
    for x in times:
        ax.axvline(x, color="#ddd", lw=0.5, zorder=0)
    for j in np.arange(VJEPA_WINDOW_S, total, VJEPA_WINDOW_S):
        ax.axvline(j, color="#c33", lw=0.6, ls=":", zorder=0)
    ax.set_xlim(0, total)


def fig_vjepa(res, total, path):
    E = res["vedges"]
    t = np.array([e["time_s"] for e in E])
    names = [f"k{k}" for k in CONTEXT_CLIPS] + [f"d{int(d)}" for d in CONTEXT_SECONDS] + ["frozen16_biased"]
    fig, axs = plt.subplots(len(names), 1, figsize=(14, 1.5 * len(names)), sharex=True)
    ins = np.array([e["insufficient"] for e in E])
    for ax, n in zip(axs, names):
        v = np.array([e[n] for e in E], float)
        _edges_bg(ax, t, total)
        ax.plot(t, v, "-", color="#4C78A8", lw=0.8)
        ax.scatter(t[~ins], v[~ins], s=12, color="#4C78A8", zorder=3)
        ax.scatter(t[ins], v[ins], s=14, facecolors="none", edgecolors="#4C78A8", zorder=3)
        ax.set_ylabel(n, rotation=0, ha="right", va="center")
    axs[-1].set_xlabel("processed time (s); grey = clip edges, red dotted = 16 s V-JEPA window joins; hollow = <4 rows on a side")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_heatmaps(res, path):
    mats = [("V-JEPA cosine (mean-pooled)", res["cos"], "viridis"),
            ("V-JEPA unbiased MMD²", res["mmd"], "magma_r")]
    mats += [(f"DINO {f}: mean anchor cosine", res["dino"][f]["mean"], "viridis") for f in ("full", "anatomy", "local")]
    fig, axs = plt.subplots(1, len(mats), figsize=(5 * len(mats), 4.6))
    for ax, (title, M, cmap) in zip(axs, mats):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("#bbb")
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cm, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("clip index")
        fig.colorbar(im, ax=ax, fraction=0.046)
    axs[0].set_ylabel("clip index (grey = unavailable)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_dino_edges(res, total, path):
    t = np.array([e["time_s"] for e in res["vedges"]])
    fig, axs = plt.subplots(4, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [1, 1, 1, 1.2]})
    for ax, f in zip(axs, ("full", "anatomy", "local")):
        E = res["dino"][f]["edges"]
        r = np.array([e["residual"] for e in E], float)
        br = np.array([e["bridged"] for e in E])
        _edges_bg(ax, t, total)
        ax.bar(t, -np.nan_to_num(r), width=1.2, color=np.where(br, "#aaa", "#F58518"))
        ax.set_ylabel(f"{f}\n−residual", rotation=0, ha="right", va="center")
    ax = axs[3]
    for f, c in zip(("full", "anatomy", "local"), ("#4C78A8", "#F58518", "#54A24B")):
        cv = res["dino"][f]["curve"]
        ax.semilogx(cv["dt_s"], cv["median_similarity"], "o-", color=c, label=f)
    ax.set_xlabel("anchor time gap (s)")
    ax.set_ylabel("median cosine")
    ax.legend(fontsize=8)
    axs[2].set_xlabel("processed time (s); bar = dissimilarity beyond the gap expectation; grey = bridged over anchorless clips")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_timelines(index, res, path):
    clips = index["clips"]
    total = clips[-1]["end_s"]
    hyps = res["groupings"]["hypotheses"]
    cons = res["groupings"]["edge_consensus"]
    fig, ax = plt.subplots(figsize=(14, 0.42 * (len(hyps) + 2) + 1))
    for y, h in enumerate(hyps):
        for i, g in enumerate(h["groups"]):
            ax.barh(y, g["end_s"] - g["start_s"], left=g["start_s"], color=COLORS[i % 2], height=0.7)
        for a in h["alternatives"]:
            if a["status"] != "unobservable":
                ax.plot([a["time_s"]] * 2, [y - 0.35, y + 0.35], color="k", lw=0.8, ls=":")
        for b in h["boundaries"]:
            if b["status"] == "uncertain":
                ax.plot(b["time_s"], y, marker="v", color="k", ms=4)
    y = len(hyps)
    for c in cons:
        if c["support"] > 0:
            col = {"consensus": "#222", "ambiguous": "#E45756", "minority": "#999"}[c["class"]]
            ax.bar(c["time_s"], c["support"] * 0.9, width=1.0, bottom=y - 0.45, color=col)
    ax.set_yticks(range(len(hyps) + 1), [h["id"] for h in hyps] + ["support (black = consensus, red = ambiguous)"])
    ax.invert_yaxis()
    ax.set_xlim(0, total)
    for c in clips[1:]:
        ax.axvline(c["start_s"], color="#eee", lw=0.4, zorder=0)
    ax.set_xlabel("processed time (s); alternating colours = groups, dotted = alternative edge, ▼ = uncertain boundary")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def agreement(hyps, n_edges, slack=0):
    sets = [{b["edge"] for b in h["boundaries"]} for h in hyps]
    A = np.zeros((len(sets), len(sets)))
    for i, a in enumerate(sets):
        for j, b in enumerate(sets):
            hit = lambda x, Y: any(abs(x - y) <= slack for y in Y)
            inter = sum(hit(x, b) for x in a) + sum(hit(y, a) for y in b)
            A[i, j] = inter / (len(a) + len(b)) if a or b else 1.0
    return A


def fig_agreement(res, path):
    hyps = res["groupings"]["hypotheses"]
    n = len(res["vedges"])
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, slack in zip(axs, (0, 1)):
        A = agreement(hyps, n, slack)
        im = ax.imshow(A, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(hyps)), [h["id"] for h in hyps], rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(hyps)), [h["id"] for h in hyps], fontsize=8)
        for i in range(len(hyps)):
            for j in range(len(hyps)):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(f"boundary agreement (Dice), {'exact edge' if not slack else '±1 edge'}", fontsize=9)
    fig.colorbar(im, ax=axs, fraction=0.025)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _table(rows, cols):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
                   for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _f(x, d=3):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def write_report(index, res, out):
    fig = out / "figures"
    fig.mkdir(exist_ok=True)
    total = index["clips"][-1]["end_s"]
    fig_vjepa(res, total, fig / "vjepa_edge_scores.png")
    fig_heatmaps(res, fig / "similarity_heatmaps.png")
    fig_dino_edges(res, total, fig / "dino_edge_scores.png")
    fig_timelines(index, res, fig / "grouping_timelines.png")
    fig_agreement(res, fig / "agreement.png")
    g = res["groupings"]
    hyps, cons = g["hypotheses"], g["edge_consensus"]
    clips = index["clips"]
    dur = np.array([c["duration_s"] for c in clips])
    summary = [{"hypothesis": h["id"], "groups": h["n_groups"], "boundaries": h["n_boundaries"],
                "uncertain": sum(b["status"] == "uncertain" for b in h["boundaries"]),
                "alternatives": sum(a["status"] != "unobservable" for a in h["alternatives"]),
                "unobservable edges": sum(a["status"] == "unobservable" for a in h["alternatives"]),
                "median group s": _f(float(np.median([x["duration_s"] for x in h["groups"]])), 1),
                "tau": _f(h["tau"], 4)} for h in hyps]
    amb = [{"edge": c["edge"], "time s": _f(c["time_s"], 2), "clips": f"{c['left_clip']}|{c['right_clip']}",
            "support": _f(c["support"], 2), "class": c["class"], "boundary in": ", ".join(c["boundary_in"]),
            "hedged in": ", ".join(c["hedged_in"]),
            "flags": ", ".join(k for k in ("vjepa_insufficient", "window_join_within_1s", "dino_bridged",
                                           "dino_fallback_full") if c[k])}
           for c in cons if c["class"] in ("consensus", "ambiguous", "minority")]
    dp_alt = [{"hypothesis": h["id"], **{k: len(v) + 1 for k, v in h["alternative_groupings"].items()}}
              for h in hyps if "alternative_groupings" in h]
    corr = res["corr"]
    names = list(corr)
    corr_rows = [{"": a, **{b: _f(corr[a][b], 2) for b in names}} for a in names]
    chk = index["checks"]
    css = ("body{font-family:sans-serif;margin:24px;max-width:1500px}table{border-collapse:collapse;font-size:12px;"
           "margin:8px 0}td,th{border:1px solid #ccc;padding:3px 6px}th{background:#f3f3f3}img{max-width:100%}"
           "h2{margin-top:32px}")
    body = f"""<h1>Micro-clip numerical grouping: {html.escape(index['case'])}</h1>
<p>{len(clips)} micro-clips, {len(clips) - 1} edges, {total:.1f} s; clip duration median {np.median(dur):.2f} s
(min {dur.min():.2f}, max {dur.max():.2f}). Inputs: cached V-JEPA rows and DINO anchor similarities only. No ground truth,
descriptions or operative notes were read. Timestamp checks: {html.escape(str(chk))}.</p>
<h2>Hypotheses</h2>{_table(summary, list(summary[0]))}
<p>DP alternative groupings: number of groups at each penalty multiple of β = τ/2:</p>{_table(dp_alt, list(dp_alt[0]))}
<h2>Grouping timelines and agreement</h2><img src="figures/grouping_timelines.png"><img src="figures/agreement.png">
<h2>V-JEPA boundary scores at micro-clip edges</h2>
<p>Unbiased RBF-MMD² (σ = {res['sigma']:.4g}) with k = 1, 2, 3 clips each side and equal-duration ±4, 8, 16 s windows;
the last row is the frozen biased 16 s detector evaluated at exact clip-edge times. Spearman correlation between
the V-JEPA (k2) and DINO edge scores: {_f(res['corr_sources']['vjepa_vs_dino_edge'], 2)}; between V-JEPA k2 and the
window-join flag: {_f(res['corr_sources']['vjepa_edge_vs_window_join'], 2)}.</p>
<img src="figures/vjepa_edge_scores.png">{_table(corr_rows, [''] + names)}
<h2>Similarity matrices</h2><img src="figures/similarity_heatmaps.png">
<h2>DINO edge scores and gap control</h2><img src="figures/dino_edge_scores.png">
<h2>Boundaries with any support, ambiguous edges and alternatives</h2>{_table(amb, list(amb[0]) if amb else [])}
"""
    (out / "report.html").write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>microclip grouping "
                                     f"{html.escape(index['case'])}</title><style>{css}</style></head><body>{body}</body></html>")
