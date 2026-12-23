"""Ground-truth readers and timeline consistency checks. EVALUATION ONLY."""
import csv
import json

FPS = 30.0

# Fine step -> anatomy class, as in the previous (tissue_segmentation) evaluation; used
# only to reproduce its anatomy-level comparison numbers.
ANATOMY = {
    "Initial examination": "NA", "Local Anesthesia": "NA", "Decongestion": "NA",
    "Removal of Middle Turbinate": "MiddleTurbinate",
    "Cutting Uncinate": "Uncinate", "Removal of Upper Uncinate": "Uncinate",
    "Removal of Lower Uncinate": "Uncinate",
    "Maxillary Antrastomy opening": "Maxillary", "Maxillary Antrostomy opening": "Maxillary",
    "Removal of Bulla Lamella": "Bulla",
    "Removal of Basal Lamella of Middle Turbinate": "Ethmoidectomy",
    "Removal of Superior Turbinate": "Ethmoidectomy",
}


def read_steps(path):
    """[{step, phase, start_s, end_s}] in annotation order (recording seconds)."""
    d = json.load(open(path))
    return [{"step": c["step"], "phase": c.get("phase"), "start_s": float(c["start_seconds"]),
             "end_s": float(c["end_seconds"])} for c in d["clips"]]


def step_boundaries(steps, tol=0.5 / FPS):
    """Internal step boundaries [{time_s, transition}] and a list of gaps/overlaps.

    A boundary is each step start after the first. Where a step does not start at the
    previous end (beyond half a frame) both edges are boundaries and the gap is listed.
    """
    out, issues = [], []
    for a, b in zip(steps, steps[1:]):
        lab = f"{a['step']} -> {b['step']}"
        if abs(b["start_s"] - a["end_s"]) > tol:
            issues.append(f"gap/overlap {a['end_s']:.3f}->{b['start_s']:.3f} s ({lab})")
            out.append({"time_s": a["end_s"], "transition": f"{a['step']} -> (gap)"})
        out.append({"time_s": b["start_s"], "transition": lab})
    return out, issues


def anatomy_boundaries(steps):
    """Previous evaluation's anatomy-level boundaries (consecutive same class merged)."""
    runs = []
    for s in steps:
        c = ANATOMY[s["step"]]
        if runs and runs[-1][1] == c:
            continue
        runs.append((round(s["start_s"] * FPS), c))
    return [{"time_s": runs[i][0] / FPS, "transition": f"{runs[i - 1][1]} -> {runs[i][1]}"}
            for i in range(1, len(runs))]


def timeline_checks(steps, recording_frames, clip_steps_csv=None, timeline_check=None):
    """Automatic consistency of the annotation with the recording. -> (ok, checks)."""
    checks = {}
    rec_end = recording_frames / FPS
    checks["steps_ordered"] = all(a["start_s"] <= b["start_s"] for a, b in zip(steps, steps[1:]))
    checks["steps_within_recording"] = all(0 <= s["start_s"] < s["end_s"] <= rec_end + 0.5 / FPS
                                           for s in steps)
    checks["last_step_end_s"] = steps[-1]["end_s"]
    checks["recording_end_s"] = round(rec_end, 4)
    checks["last_step_ends_at_recording_end"] = abs(steps[-1]["end_s"] - rec_end) <= 0.5 / FPS
    ok = checks["steps_ordered"] and checks["steps_within_recording"] \
        and checks["last_step_ends_at_recording_end"]
    if clip_steps_csv:
        rows = list(csv.DictReader(open(clip_steps_csv)))
        checks["clip_steps_rows"] = len(rows)
        if rows:
            st = [float(r["start_s"]) for r in rows]
            en = [float(r["end_s"]) for r in rows]
            checks["clip_steps_contiguous"] = all(abs(a - b) <= 1e-3 for a, b in zip(en, st[1:]))
            checks["clip_steps_first_start_frames"] = round(st[0] * FPS, 2)
            checks["clip_steps_last_end_matches_recording"] = abs(en[-1] - rec_end) <= 0.5 / FPS
            ok = ok and checks["clip_steps_contiguous"] and checks["clip_steps_last_end_matches_recording"]
            if timeline_check:
                tc = json.load(open(timeline_check))
                n_dec = [c["decoded_frames"] for c in tc["per_clip"]]
                lens = [round((b - a) * FPS) for a, b in zip(st, en)]
                checks["clip_steps_offset_matches_image_offset"] = \
                    round(st[0] * FPS) == tc["global_offset_frames"]
                checks["clip_steps_lengths_match_decoded_clips"] = lens == n_dec
                ok = ok and checks["clip_steps_offset_matches_image_offset"] \
                    and checks["clip_steps_lengths_match_decoded_clips"]
    checks["ok"] = bool(ok)
    return bool(ok), checks
