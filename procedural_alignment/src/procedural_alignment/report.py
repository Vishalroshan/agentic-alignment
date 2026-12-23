"""Timeline figure and report.html for one procedural alignment run (no annotations anywhere)."""
import html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from semantic_refinement.report import sig_cell, table  # noqa: E402

E = html.escape
CMAP = plt.get_cmap("tab20")


def fig_timelines(ctx, configs, path):
    total = ctx["clips"][-1]["end_s"]
    fig, axs = plt.subplots(2 * len(configs), 1, figsize=(15, 1.0 * 2 * len(configs) + 1.0), sharex=True)
    for k, c in enumerate(configs):
        for j, phase in enumerate(("initial", "final")):
            ax, seg = axs[2 * k + j], c[phase]["segmentation"]
            for g in seg["groups"]:
                col = "#eeeeee" if g["step"] is None else CMAP((g["step"] - 1) % 20)
                ax.axvspan(g["start_s"], g["end_s"], color=col, zorder=1, hatch="//" if g["ambiguous"] else None,
                           ec="#999" if g["ambiguous"] else None, lw=0)
                if g["step"]:
                    ax.text((g["start_s"] + g["end_s"]) / 2, 0.5, str(g["step"]), ha="center", va="center", fontsize=7)
            for b in seg["boundaries"]:
                ax.axvline(b["time_s"], color="#333", lw=0.8, zorder=2)
            if phase == "final":
                for a in c["refinement"]["applied"]:
                    m, col = ("v", "#d62728") if a["kind"] == "split" else ("x", "#2ca02c")
                    ax.plot(a["time_s"], 0.85, m, color=col, ms=7, zorder=3)
            ax.set_yticks([])
            ax.set_ylabel(f"{c['id']}\n{phase} ({seg['n_groups']})", rotation=0, ha="right", va="center", fontsize=7)
            ax.set_xlim(0, total)
    axs[-1].set_xlabel("processed time (s); number = assigned note step; grey = unmatched; hatched = ambiguous; "
                       "red ▼ split, green × merge")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def compat_cell(a):
    if not a:
        return "—"
    return "<br>".join(
        f"<b>{s}</b> {E(r['compatibility'])}"
        + (f"<br>&nbsp;+ {E('; '.join(r['support']))}" if r["support"] else "")
        + (f"<br>&nbsp;− {E('; '.join(r['contradict']))}" if r["contradict"] else "")
        + (f"<br>&nbsp;? {E('; '.join(r['missing']))}" if r["missing"] else "")
        + (f"<br>&nbsp;alt {r['alternatives']}" if r["alternatives"] else "")
        + (f"<br>&nbsp;<i>{E(r['uncertainty'])}</i>" if r["uncertainty"] else "")
        for s, r in sorted(a.items(), key=lambda x: int(x[0])))


def write_report(case, configs, al, notes, resolved, out):
    (out / "figures").mkdir(exist_ok=True)
    fig_timelines(al.ctx, configs, out / "figures" / "timelines.png")
    names = {v: {s: n["name"] for s, n in notes[v].items()} for v in notes}
    P = [f"<h1>Procedural alignment: {E(case)}</h1>",
         "<p>Semantically refined groups (semantic_refinement v1) aligned to the documented step sequence with a "
         "soft-order prior, then one note-guided merge/split round. Compatibility is judged by Qwen3.5-9B from text "
         "signatures; EXPECTED note lines are hypotheses, not observations; missing evidence scores 0, not negative. "
         "No annotations are used anywhere in this report.</p>",
         '<img src="figures/timelines.png" style="max-width:100%">',
         "<h2>Summary</h2>",
         table(["config", "groups initial→final", "merges", "splits", "unmatched groups (final)", "unmatched steps (final)",
                "ambiguous groups (final)"],
               [[E(c["id"]), f"{c['initial']['segmentation']['n_groups']}→{c['final']['segmentation']['n_groups']}",
                 sum(a["kind"] == "merge" for a in c["refinement"]["applied"]),
                 sum(a["kind"] == "split" for a in c["refinement"]["applied"]),
                 len(c["final"]["alignment"]["unmatched_groups"]), E(str(c["final"]["alignment"]["unmatched_steps"])),
                 sum(g["ambiguous"] for g in c["final"]["alignment"]["groups"])] for c in configs])]
    if resolved:
        P += ["<h2>Resolved Step A/Step B references (V2 pairs)</h2>",
              table(["pair", "origin", "before", "after"],
                    [[E(str(r["pair"])), E(r["origin"]), E(r["before"]), E(r["after"])] for r in resolved])]
    for c in configs:
        v = c["notes"]
        P.append(f"<h2>{E(c['id'])}</h2>")
        for phase in ("initial", "final"):
            al_doc = c[phase]["alignment"]
            seg = c[phase]["segmentation"]["groups"]
            P += [f"<h3>{phase} alignment (score {al_doc['total_score']})</h3>",
                  table(["group", "time s", "step", "alternatives (deficit)", "compatibility (+ support, − contradict, ? missing)"],
                        [[E(r["group"]), f"{g['start_s']:.1f}–{g['end_s']:.1f}",
                          E(f"{r['step']} {names[v][r['step']]}" if r["step"] else "unmatched"),
                          E(", ".join(f"{a['step'] or 'unmatched'} ({a['deficit']})" for a in r["alternatives"])),
                          compat_cell(al.compat_cache[(v, r["group"])]["assessments"])]
                         for r, g in zip(al_doc["groups"], seg)])]
        ref = c["refinement"]
        P += ["<h3>Merge review</h3>",
              table(["pair", "step", "accepted", "response", "cited frames"],
                    [[E(m["pair"]), m["step"], "yes" if m["accepted"] else E(f"no: {m['not_accepted_because']}"),
                      E(str(m["response"])), E(", ".join(f"{x['label']}={x['frame_id']}" for x in m["cited_frames"]))]
                     for m in ref["merge_review"]]) if ref["merge_review"] else "<p>no candidates</p>",
              "<h3>Split review</h3>",
              table(["group", "steps", "accepted", "response", "cited frames"],
                    [[E(s["group"]), E(str(s["steps"])), "yes" if s["accepted"] else E(f"no: {s['not_accepted_because']}"),
                      E(str(s["response"])), E(", ".join(f"{x['label']}={x['frame_id']}" for x in s["cited_frames"]))]
                     for s in ref["split_review"]]) if ref["split_review"] else "<p>no candidates</p>"]
        mod = ref["modified_groups"]
        if mod:
            P += ["<h3>Regenerated signatures (modified groups)</h3>",
                  table(["group", "signature"], [[E(k), sig_cell(al.A.sigs.get(k))] for k in mod])]
    P.append("<h2>Documented steps as presented</h2>")
    for v in notes:
        P += [f"<h3>{E(v)}</h3>", "<pre>" + E("\n\n".join(notes[v][s]["text"] for s in sorted(notes[v]))) + "</pre>"]
    css = ("body{font-family:sans-serif;max-width:1400px;margin:auto}table{border-collapse:collapse;font-size:12px}"
           "td,th{border:1px solid #ccc;padding:3px;vertical-align:top}pre{white-space:pre-wrap;font-size:11px}")
    (out / "report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Procedural alignment "
                                     f"{E(case)}</title><style>{css}</style></head><body>{''.join(P)}</body></html>")
