"""report.html: reviewed steps next to their densified signatures, pair relationships and validation."""
import html

from .validate import PAIR_FIELDS, STEP_FIELDS

E = html.escape
COLOR = {"documented": "#1f6f2f", "general_knowledge": "#1f4f8f", "inferred_visual": "#8f4f1f"}


def claims(lst):
    if not isinstance(lst, list):
        return "<i>missing</i>"
    return "<br>".join(f"<span style='color:{COLOR.get(c.get('basis'), '#c00')}'>• {E(str(c.get('text')))}</span> "
                       f"<small>[{E(str(c.get('basis')))}{'; ' + ', '.join(map(str, c.get('sources') or [])) if c.get('sources') else ''}]</small>"
                       for c in lst if isinstance(c, dict))


def issues(v):
    return "".join(f"<div class='e'>error: {E(x)}</div>" for x in v["errors"]) + \
           "".join(f"<div class='w'>warning: {E(x)}</div>" for x in v["warnings"])


def write_report(case, steps, dense, pairs, sents, validation, out):
    parts = [f"<h1>Operative-note densification: {E(case)}</h1>",
             f"<p>Sequence unchanged: <b>{validation['sequence_unchanged']}</b>; items with errors: "
             f"{validation['items_with_errors']} of {validation['n_steps'] + validation['n_pairs']}; warnings: "
             f"{validation['n_warnings']}; claim bases: {E(str(validation['basis_counts']))}.</p>",
             "<p>Legend: " + " ".join(f"<span style='color:{c}'>{b}</span>" for b, c in COLOR.items())
             + ". Anatomical directions are anatomical, not image positions.</p>",
             "<details><summary>Note sentences</summary>" + "<br>".join(f"<b>{i}</b> {E(t)}" for i, t in sents)
             + "</details>"]
    for s, d in zip(steps, dense):
        doc = d["documented"]
        orig = (f"<b>target</b> {E(s['anatomical_target'])}<br><b>description</b> {E(s['description'])}<br>"
                f"<b>actions</b> {E('; '.join(s['actions']))}<br><b>instruments</b> {E('; '.join(s['instruments']) or '—')}"
                f"<br><b>spatial</b> {E('; '.join(s['spatial_details']) or '—')}<br><b>expected change</b> "
                f"{E(s['expected_anatomical_change'])}<br><b>sources</b> {', '.join(doc['source_sentences'])}<br>"
                f"<b>reviewer uncertainties</b> {E('; '.join(s['uncertainties']) or '—')}")
        rows = "".join(f"<tr><th>{f.replace('_', ' ')}</th><td>{claims(d['expected'][f])}</td></tr>" for f in STEP_FIELDS)
        parts.append(f"<h2>Step {s['step_id']}: {E(s['step_name'])}</h2><table><tr><td style='width:35%'>"
                     f"<h4>Reviewed step</h4>{orig}</td><td><h4>Densified</h4><table>{rows}</table>"
                     f"{issues(d['validation'])}</td></tr></table>")
    parts.append("<h2>Neighbouring steps</h2>")
    for p in pairs:
        rows = "".join(f"<tr><th>{f.replace('_', ' ')}</th><td>{claims(p[f])}</td></tr>" for f in PAIR_FIELDS)
        parts.append(f"<h3>Steps {p['steps'][0]} → {p['steps'][1]}: {E(p['names'][0])} → {E(p['names'][1])}</h3>"
                     f"<p>structures: <b>{E(str(p['structures']))}</b>; visual difficulty: "
                     f"<b>{E(str(p['visual_difficulty']))}</b></p><table>{rows}</table>{issues(p['validation'])}")
    style = ("<style>body{font-family:sans-serif;max-width:1400px;margin:auto}table{border-collapse:collapse;"
             "font-size:13px}td,th{border:1px solid #ccc;padding:4px 6px;vertical-align:top;text-align:left}"
             "th{width:170px;background:#f5f5f5}.e{color:#c00}.w{color:#a60;font-size:12px}</style>")
    (out / "report.html").write_text(f"<html><head><meta charset='utf-8'>{style}</head><body>{''.join(parts)}</body></html>")


def write_v2_report(case, rows, v1, ready, expert, validation, path):
    """report.md: V1 vs V2 counts, then every removed, rejected, corrected, relabelled and quarantined V1 claim."""
    def cell(s):
        return str(s or "").replace("|", "\\|").replace("\n", " ")

    by = {}
    for r in rows.values():
        by.setdefault(r["verdict"], []).append(r)
    v1_basis = {}
    for c in v1.values():
        v1_basis[c.get("basis")] = v1_basis.get(c.get("basis"), 0) + 1
    n, rv = validation["counts"], validation["review"]
    regen = validation["regenerated"]
    L = [f"# Operative-note densification V2 vs V1 ({case})", "",
         "V2 keeps only claims that survive a manual review of all V1 claims. Documented claims (A) quote the step's own "
         "passage verbatim. Anatomical/procedural knowledge (B) is quarantined in `expert_verification.json`. Visual "
         "hypotheses (C) are conditional on an A quote. `alignment_ready.json` holds A and C only.", "",
         "| | V1 | V2 |", "|---|---|---|",
         f"| claims | {len(v1) - 2 * len(ready['pairs'])} (+{len(ready['pairs'])} structure enums, "
         f"{len(ready['pairs'])} difficulty ratings) | {n['A'] + n['C']} alignment-ready |",
         f"| labels | " + ", ".join(f"{k} {v}" for k, v in sorted(v1_basis.items(), key=str) if k != "enum")
         + f" | A {n['A']}, C {n['C']}; B quarantined {n['B_quarantined']}; rejected {n['rejected']} |",
         f"| difficulty rating | all {len(ready['pairs'])} 'moderate' | removed; shared evidence listed per pair |",
         f"| sequence unchanged | yes | {'yes' if validation['sequence_unchanged'] else 'NO'} |",
         f"| Qwen requests | 23 | {sum(1 + bool(g['first_attempt']) for g in regen)} (visual hypotheses for steps "
         f"{', '.join(str(g['step_id']) for g in regen) or 'none'}) |", "",
         "Verdicts on the V1 claims: " + ", ".join(f"{k} {v}" for k, v in sorted(rv["verdicts"].items())) + ".",
         f"New documented rows added from the passages: {rv['new_rows']} (targets and documented spatial details).", "",
         "Removed or rejected, by category: " + ", ".join(f"{k} {v}" for k, v in
                                                          sorted(rv["removed_or_rejected_by_category"].items(),
                                                                 key=lambda x: -x[1])) + ".", "",
         "## Grounding", "",
         f"- {validation['passages']['n']} step-specific passages, each located verbatim in the note; none overlap.",
         "- Sentences split between steps: " + "; ".join(f"{s} -> steps {v}" for s, v in
                                                         validation["passages"]["sentences_split_between_steps"].items())
         + ". V1 cited these whole sentences, which let step 11 content leak into step 10.",
         "- Ambiguous terms are flagged, not corrected: " + "; ".join(
             f"'{f['term']}' (step {', '.join(map(str, f['steps']))})" for s in ready["steps"] for f in s["term_flags"])
         + ".",
         f"- Automated checks on every A/C claim: quote verbatim in its own passages, anatomy words only from its passages "
         f"(neighbours' too for comparisons), instrument names verbatim, no sides or image positions. Excluded by these "
         f"checks: {len(validation['claims_excluded_by_checks'])}. Leakage warnings: "
         f"{sum(bool(v['warnings']) for v in validation['items'].values())}.",
         "- Not automated: anatomical correctness and contradictions (manual review only).", ""]
    warned = [(k, w) for k, v in validation["items"].items() for w in v["warnings"]]
    if warned:
        L += ["Leakage warnings (word overlap with a neighbour's passage; each checked by hand):", ""]
        L += [f"- {k}: {w.split(': ', 1)[1]}" for k, w in warned] + [""]
    if regen:
        L += ["## Targeted regeneration (Qwen3.5-9B, `prompts/visual_v2.md`)", ""]
        for g in regen:
            got = [c for c in ready["steps"][g["step_id"] - 1]["visual_hypotheses"] if c["origin"].startswith("qwen_v2")]
            L.append(f"- step {g['step_id']}: {g['returned']} returned, {g['admitted']} admitted"
                     + "".join(f"\n  - if \"{c['quote'][0]}\": {c['text']}" for c in got))
        L.append("")
    for verdict, title, cols in (
            ("rejected", "Rejected (believed incorrect; listed for expert confirmation)", ("V1 claim", "reason")),
            ("quarantined", "Quarantined: unverified anatomical or procedural knowledge (layer B)", ("V1 claim", "verify")),
            ("corrected", "Corrected", ("V1 claim", "V2 claim", "reason")),
            ("relabelled", "Relabelled", ("V1 claim [basis]", "V2 layer", "reason")),
            ("removed", "Removed", ("V1 claim", "reason"))):
        rs = by.get(verdict, [])
        L += [f"## {title} ({len(rs)})", "", "| id | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for r in rs:
            old = v1[r["id"]].get("text")
            if verdict == "corrected":
                vals = (old, f"[{r['layer']}] {r['text'] or old}", r["reason"])
            elif verdict == "relabelled":
                vals = (f"{old} [{v1[r['id']].get('basis')}]", r["layer"], r["reason"])
            else:
                vals = (old, r["reason"].removeprefix("verify: "))
            L.append(f"| {r['id']} | " + " | ".join(cell(v) for v in vals) + " |")
        L.append("")
    L.append(f"Kept unchanged: {len(by.get('keep', []))} claims (listed in `claim_review.json`).")
    path.write_text("\n".join(L) + "\n")
