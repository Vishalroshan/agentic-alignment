"""Timeline figure and report.html for one semantic refinement run (no annotations anywhere)."""
import html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

E = html.escape


def fig_timelines(ctx, res, path):
    total = ctx["clips"][-1]["end_s"]
    edges = [c["start_s"] for c in ctx["clips"][1:]]
    fig, axs = plt.subplots(2 * len(res), 1, figsize=(15, 1.1 * 2 * len(res) + 0.6), sharex=True)
    for k, r in enumerate(res):
        for j, (name, g) in enumerate((("original", r["original"]), ("refined", r["refined"]))):
            ax = axs[2 * k + j]
            for x in edges:
                ax.axvline(x, color="#e6e6e6", lw=0.5, zorder=0)
            for i, grp in enumerate(g["groups"]):
                ax.axvspan(grp["start_s"], grp["end_s"], color=["#9ecae9", "#c6dbef"][i % 2], zorder=1)
            for b in g["boundaries"]:
                ax.axvline(b["time_s"], color="#333", lw=1.0, zorder=2)
            if name == "refined":
                for rv in r["revisions"]:
                    m, c = ("v", "#d62728") if rv["kind"] == "split" else ("x", "#2ca02c")
                    ax.plot(rv["time_s"], 0.5, m, color=c, ms=8, zorder=3)
                    ax.annotate(rv["id"], (rv["time_s"], 0.85), ha="center", fontsize=7)
            ax.set_yticks([])
            ax.set_ylabel(f"{r['start']}\n{name} ({g['n_groups']})", rotation=0, ha="right", va="center", fontsize=8)
            ax.set_xlim(0, total)
    axs[-1].set_xlabel("processed time (s); grey = clip edges; red ▼ = split added a boundary; green × = merge removed one")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{E(h)}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def sig_cell(s):
    if not s or not s.get("record"):
        return f"<i>no valid signature</i> {E('; '.join(s.get('errors', [])) if s else '')}"
    g, c = s["record"]["signature"], s["record"]["consistency"]
    prog = "; ".join(f"{p.get('clips')}: {p.get('activity')}" for p in g.get("progression") or [] if isinstance(p, dict))
    chg = "; ".join(f"{p.get('clips')}: {p.get('change')}" for p in g.get("anatomical_changes") or [] if isinstance(p, dict))
    return (f"<b>start</b> {E(str(g.get('initial_state')))}<br><b>activity</b> {E(str(g.get('dominant_activity')))} "
            f"({E(str(g.get('activity_location')))}, image-relative)<br><b>progression</b> {E(prog)}<br>"
            f"<b>changes</b> {E(chg)}<br><b>end</b> {E(str(g.get('final_state')))}<br>"
            f"<b>uncertain</b> {E('; '.join(map(str, g.get('uncertainties') or [])))}<br>"
            f"<b>consistency</b> {E(c['decision'])} ({E(c['evidence'])}): {E(str(c.get('reason')))}")


def write_report(ctx, res, A, out):
    (out / "figures").mkdir(exist_ok=True)
    fig_timelines(ctx, res, out / "figures" / "timelines.png")
    parts = [f"<h1>Semantic grouping refinement: {E(ctx['case'])}</h1>",
             "<p>Starting groupings come from numerical_grouping v1. Signatures, consistency judgements and "
             "neighbour comparisons are Qwen3.5-9B text-only readings of cached clip observations; image positions "
             "are image-relative. No annotations, operative notes, images or video were used.</p>",
             '<img src="figures/timelines.png" style="max-width:100%">',
             table(["start", "groups before", "groups after", "merges", "splits", "rounds", "converged"],
                   [[E(r["start"]), r["original"]["n_groups"], r["refined"]["n_groups"],
                     sum(v["kind"] == "merge" for v in r["revisions"]), sum(v["kind"] == "split" for v in r["revisions"]),
                     len(r["iterations"]), r["converged"]] for r in res])]
    for r in res:
        parts.append(f"<h2>{E(r['start'])}: boundary revisions</h2>")
        rows = []
        for v in r["revisions"]:
            j = v["model_judgement"]
            n = v["numerics"]
            rows.append([v["id"], v["iteration"], v["kind"], f"{v['time_s']:.1f}",
                         f"{E(v['left_clip'])} | {E(v['right_clip'])}", E(" + ".join(v["groups_before"])),
                         E(f"{j.get('relation') or j.get('decision')} ({j.get('evidence')}); basis "
                           f"{j.get('basis') or j.get('split_basis')}: {j.get('reason')}"
                           + (f" Alternative: {j.get('alternative')}" if j.get("alternative") else "")),
                         f"V {n['vjepa_k2_pct']:.2f} / D {n['dino_change_pct'] if n['dino_change_pct'] is not None else 'n/a'}",
                         E(v["status_in_start"])])
        parts.append(table(["id", "round", "kind", "time s", "edge", "groups", "model judgement",
                            "numerical change pct (V-JEPA / DINO)", "status in start"], rows)
                     if rows else "<p>No revisions.</p>")
        blocked = [b for it in r["iterations"] for b in it["blocked"]]
        if blocked:
            parts.append("<h3>Blocked proposals</h3>" + table(["kind", "time s", "reason"],
                         [[b["kind"], f"{b['time_s']:.1f}", E(b["reason"])] for b in blocked]))
        last = r["iterations"][-1]
        parts.append("<h3>Final neighbour comparisons</h3>" + table(
            ["edge time s", "relation", "evidence", "merge?", "why not", "reason"],
            [[f"{A.cmps[m['pair']]['time_s']:.1f}", E(str(m["relation"])), E(str(m["evidence"])), m["proposed"],
              E(str(m["not_actionable_because"] or "")), E(str((A.cmps[m['pair']]['record'] or {}).get('reason')))]
             for m in last["merge_review"]]))
        parts.append("<h3>Refined group signatures</h3>" + table(
            ["group", "time s", "clips", "signature and consistency"],
            [[E(g["key"]), f"{g['start_s']:.1f}–{g['end_s']:.1f}", len(g["clips"]), sig_cell(A.sigs[g["key"]])]
             for g in r["refined"]["groups"]]))
    style = ("<style>body{font-family:sans-serif;max-width:1500px;margin:auto}table{border-collapse:collapse;"
             "font-size:12px;margin:8px 0}td,th{border:1px solid #ccc;padding:3px 6px;vertical-align:top}</style>")
    (out / "report.html").write_text(f"<html><head><meta charset='utf-8'>{style}</head><body>{''.join(parts)}</body></html>")
