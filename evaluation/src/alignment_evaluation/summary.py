"""Consolidated markdown report across cases from per-case evaluation outputs."""
import argparse
import json
import os


def fmt(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def source_of(vj):
    prov = load(os.path.join(vj, "provenance.json"))
    if prov:
        return "legacy cache (symlinked)", prov["legacy_meta"].get("crop_x0")
    meta = load(os.path.join(vj, "meta.json")) or {}
    vid = meta.get("input_video") or meta.get("masks_run") or "?"
    return f"video `{os.path.relpath(vid)}`", meta.get("crop_x0")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--run", default="v1")
    p.add_argument("--timeline-checks")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows, L = [], []
    for c in a.cases:
        ev = load(os.path.join(a.outputs, c, "evaluation", a.run, "evaluation.json"))
        if ev is None:
            raise SystemExit(f"missing evaluation for {c}")
        src, x0 = source_of(os.path.join(a.outputs, c, "vjepa", a.run))
        tc = load(os.path.join(a.timeline_checks, f"{c}.json")) if a.timeline_checks else None
        rows.append((c, ev, src, x0, tc))

    L.append(f"# Boundary proposals {a.run}: all cases\n")
    L.append("Full-scene V-JEPA 2.1 trajectory, RBF-MMD (bandwidth 0.5 × case median distance), "
             "2 s candidate grid, 16 s | 16 s windows, 8 s NMS, all ranked NMS candidates kept. "
             "No ground truth used for generation or selection. Recall uses optimal one-to-one "
             "matching of all retained candidates to internal step boundaries (recording time).\n")
    L.append("| Case | V-JEPA input | crop x0 | Duration (s) | Offset (frames) | Valid / timesteps "
             "| Dense cand. (scored) | NMS cand. | GT alignment | #GT | R@1 | R@3 | R@5 | R@10 "
             "| Median nearest (s) | K for full recall @5 / @10 s |")
    L.append("|" + "---|" * 16)
    for c, ev, src, x0, _ in rows:
        r = ev.get("candidate_recall") or {}
        k = ev.get("k_for_full_recall") or {}
        L.append(f"| {c} | {src} | {fmt(x0)} | {fmt(ev['processed_duration_s'], 1)} | "
                 f"{ev['source_offset_frames']} | {fmt(ev.get('n_valid_embeddings'))} / "
                 f"{fmt(ev.get('n_timesteps'))} | {ev['n_dense_candidates']} "
                 f"({ev['n_scored_candidates']}) | {ev['n_nms_candidates']} | "
                 f"{ev['alignment_status']}{'' if ev['metrics_reported'] else ' (no metrics)'} | "
                 f"{fmt(ev.get('n_gt_step_boundaries'))} | "
                 + " | ".join(fmt(r.get(t)) for t in ("1s", "3s", "5s", "10s"))
                 + f" | {fmt((ev.get('nearest_distance_s') or {}).get('median'), 1)} | "
                 f"{fmt(k.get('5s'))} / {fmt(k.get('10s'))} |")

    L.append("\n## Recall vs number of top-ranked candidates\n")
    L.append("| Case | K | R@1 | R@3 | R@5 | R@10 |")
    L.append("|---|---|---|---|---|---|")
    for c, ev, *_ in rows:
        for k, v in (ev.get("recall_at_k") or {}).items():
            L.append(f"| {c} | {k[2:]} | " + " | ".join(fmt(v[t]) for t in ("1s", "3s", "5s", "10s")) + " |")
    L.append("\nFull curves: `outputs/<case>/evaluation/<run>/recall_at_k.csv` and `recall_at_k.png`.\n")

    L.append("## Distance from each ground-truth boundary to the nearest candidate\n")
    for c, ev, *_ in rows:
        if not ev.get("gt_boundaries"):
            continue
        L.append(f"**{c}**\n")
        L.append("| GT time (s) | Transition | Nearest cand. (s) | Offset (s) | Cand. rank |")
        L.append("|---|---|---|---|---|")
        for g in ev["gt_boundaries"]:
            L.append(f"| {g['time_s']:.2f} | {g['transition']} | {g['nearest_candidate_s']:.2f} | "
                     f"{g['signed_offset_s']:+.2f} | {g['nearest_candidate_rank']} |")
        L.append("")

    L.append("## Comparison with previous results (tissue_segmentation vjepa_v1)\n")
    L.append("Previous runs reported anatomy-level boundaries with the top-K NMS peaks, K = number "
             "of GT boundaries (an oracle count; diagnostic only). The same definition is recomputed "
             "here for a like-for-like check.\n")
    L.append("| Case | Score max abs diff | NMS ranking identical | Prev. F1 @1/3/5/10 s | This run F1 @1/3/5/10 s |")
    L.append("|---|---|---|---|---|")
    for c, ev, *_ in rows:
        pc = ev.get("previous_comparison")
        if not pc:
            L.append(f"| {c} | no previous run | | | |")
            continue
        old = (pc.get("previous_reported") or {}).get("f1", {})
        new = (pc.get("this_run_same_definition") or {}).get("f1", {})
        L.append(f"| {c} | {fmt(pc['score_max_abs_diff'], 3) if pc['score_max_abs_diff'] is not None else '–'} "
                 f"| {pc['nms_ranking_identical']} | "
                 + "/".join(fmt(old.get(t)) for t in ("1s", "3s", "5s", "10s")) + " | "
                 + ("/".join(fmt(new.get(t)) for t in ("1s", "3s", "5s", "10s")) if new else "withheld")
                 + " |")

    L.append("\n## Timeline checks, discrepancies and failures\n")
    for c, ev, src, x0, tc in rows:
        items = list(ev.get("issues", []))
        if not ev["metrics_reported"]:
            items.append(f"metrics withheld: {ev.get('metrics_withheld_reason')} — {ev.get('alignment_note')}")
        if ev.get("n_invalid_real_timesteps"):
            items.append(f"{ev['n_invalid_real_timesteps']} real timesteps invalid (tool masks left "
                         f"<24 non-tool tokens); excluded from the trajectory")
        if tc:
            items.append(f"clips→recording offset {tc['global_offset_frames']} frames (image-matched; "
                         f"next-best shift error ×{tc['second_best_error'] / max(tc['global_offset_error'], 1e-9):.0f}); "
                         f"{len(tc['boundary_shift_mismatches'])} clip-boundary gaps/overlaps; "
                         f"{len(tc['boundaries_not_image_checked'])} clip edges not image-checkable")
            if tc["raw_decoded_frames"] != tc["raw_declared_frames"]:
                items.append(f"recording truncated: {tc['raw_decoded_frames']}/{tc['raw_declared_frames']} "
                             f"frames decodable")
        L.append(f"- **{c}**: " + ("; ".join(items) if items else "none"))
    open(a.out, "w").write("\n".join(L) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
