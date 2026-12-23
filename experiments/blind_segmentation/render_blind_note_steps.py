"""Single-configuration review video for a note-guided run: the agent's segments with their operative-note steps.

    conda run -n tis_seg python experiments/blind_segmentation/render_blind_note_steps.py case_B A2_note_guided
    -> outputs/<case>/evaluation/blind_v1/review_A2_note_steps.mp4   (needs evaluate_blind.py first)

Video 1280x720; right panel lists the reviewed operative-note steps with the agent's alignment status, the steps
it assigned to the current fixed-budget segment highlighted. At every predicted cut (unconstrained set) a banner
gives the agent's transition description and whether a GT boundary lies within 5 s; green strip = GT boundary.
Timelines: GT, agent fixed (labelled with note steps), agent unconstrained. No audio; local only.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_blind_review import BG, BLIND, GREEN, GT_COLS, RED, SHORT, YELLOW, font, text_panel  # noqa: E402

W, H, FPS = 1920, 1080, 30
VW, VH, TOP = 1280, 720, 48
CAP_Y, CAP_H = TOP + VH, 122
TL_X0, TL_X1, TL_Y0, ROW_H, ROW_GAP = 250, 1890, 902, 30, 12
ORANGE = (255, 166, 77)


def x_of(t, T):
    return int(TL_X0 + (TL_X1 - TL_X0) * t / T)


def steps_panel(steps, status, active, prep_active, unmatched):
    im = Image.new("RGB", (W - VW, VH), (30, 30, 36))
    d = ImageDraw.Draw(im)
    d.text((14, 10), "Operative-note steps (reviewed)", font=font(20, True), fill=(235, 235, 235))
    d.text((14, 38), "highlighted = steps the agent assigned to the current segment", font=font(13), fill=(160, 160, 160))
    y = 64
    rows = [("P", "Preparation (excluded from the note steps)", "", prep_active)] + \
           [(str(i + 1), s, status.get(i + 1, ""), (i + 1) in active) for i, s in enumerate(steps)]
    for num, name, st, on in rows:
        h = 50
        if on:
            d.rectangle([6, y - 2, W - VW - 8, y + h - 6], fill=(120, 75, 30), outline=ORANGE, width=2)
        d.text((14, y), num, font=font(20, True), fill=ORANGE if on else (150, 150, 150))
        d.text((48, y), name[:56], font=font(16, on), fill=(250, 250, 250) if on else (190, 190, 190))
        if st:
            d.text((48, y + 23), st[:84], font=font(13), fill=(225, 210, 190) if on else (135, 135, 135))
        y += h
    if unmatched:
        d.rectangle([6, y + 2, W - VW - 8, y + 40], fill=(70, 70, 80), outline=(200, 200, 200), width=2)
        d.text((14, y + 10), "Current segment: not matched to any note step", font=font(16, True), fill=(240, 240, 240))
    return np.asarray(im)


def main():
    case, name = sys.argv[1], sys.argv[2]
    real = json.load(open(Path("agentic_segmentation_blind_admin/alias_map.json")))["alias_to_case"][case]
    out = Path("outputs") / real / "evaluation" / "blind_v1"
    ev = json.load(open(out / "evaluation.json"))
    T, gt, gtb = ev["video_s"], ev["gt_steps"], ev["gt_boundaries_s"]
    e = ev["configs"][name]
    raw = {k: json.load(open(BLIND / name / "predictions" / case / f"{case}_{k}.json")) for k in ("fixed", "unconstrained")}
    note = json.load(open(BLIND / name / case / "operative_note" / "steps_from_note.json"))
    steps = [s.get("name") or s.get("step_name") for s in note["steps"]]
    status = {}
    for key, v in raw["fixed"].get("note_alignment", {}).items():
        m = re.match(r"(\d+)\s", key)
        if m and isinstance(v, dict):
            status[int(m.group(1))] = "agent: " + str(v.get("status", ""))
    segs = e["fixed"]["segments"]
    for s, rs in zip(segs, raw["fixed"]["segments"]):
        s["text"] = " ".join(str(rs.get(f, "")) for f in ("initial_state", "activity_progression"))
    trans_txt = {float(b["time_s"]): b.get("transition", "") for b in raw["unconstrained"]["boundaries"]}

    # static canvas
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((14, 10), f"{case} - A2 note-guided: operative-note steps", font=font(22, True), fill=(230, 230, 230))
    d.rectangle([0, TOP, VW - 1, TOP + VH - 1], outline=ORANGE, width=2)
    rows = [("Ground truth", None), ("A2 fixed", "fixed"), ("A2 unconstrained", "unconstrained")]
    for r, (label, kind) in enumerate(rows):
        y = TL_Y0 + r * (ROW_H + ROW_GAP)
        d.text((14, y + 4), label, font=font(18, True), fill=(220, 220, 220) if kind is None else ORANGE)
        if kind is None:
            for i, s in enumerate(gt):
                xa, xb = x_of(s["start_s"], T), x_of(s["end_s"], T)
                d.rectangle([xa, y, xb, y + ROW_H], fill=GT_COLS[i % len(GT_COLS)])
                lab, f = SHORT.get(s["step"], s["step"]), font(13)
                while lab and d.textlength(lab, font=f) > xb - xa - 6:
                    lab = lab[:-1]
                d.text((xa + 3, y + 7), lab, font=f, fill=(240, 240, 240))
            continue
        p = e[kind]
        edges = [0.0, *p["boundaries_s"], T]
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            d.rectangle([x_of(a, T), y, x_of(b, T), y + ROW_H],
                        fill=tuple(int(v) for v in np.array(ORANGE) * (0.45 if i % 2 else 0.3)))
            lab, f = "/".join(map(str, p["segments"][i].get("note_steps", []))) or "-", font(13)
            if d.textlength(lab, font=f) < x_of(b, T) - x_of(a, T) - 4:
                d.text((x_of(a, T) + 3, y + 7), lab, font=f, fill=(245, 245, 245))
        for q in p["per_prediction"]:
            x = x_of(q["time_s"], T)
            d.rectangle([x - 2, y - 3, x + 2, y + ROW_H + 3], fill=GREEN if q["match_5s"] else RED)
    y_end = TL_Y0 + len(rows) * (ROW_H + ROW_GAP)
    for g in gtb:
        for yy in range(TL_Y0 + ROW_H, y_end - ROW_GAP, 6):
            d.line([x_of(g, T), yy, x_of(g, T), yy + 3], fill=(150, 230, 170), width=1)
    for s in range(0, int(T) + 1, 30):
        d.line([x_of(s, T), y_end - 6, x_of(s, T), y_end], fill=(150, 150, 150))
        d.text((x_of(s, T) - 12, y_end + 1), f"{s // 60}:{s % 60:02d}", font=font(13), fill=(170, 170, 170))
    d.text((14, y_end + 22), "ticks: green = within 5 s of a GT boundary, red = not; dashed = GT boundaries; "
           "numbers = note steps assigned by the agent", font=font(13), fill=(150, 150, 150))
    canvas = np.asarray(im).copy()

    fixed = set(e["fixed"]["boundaries_s"])
    cuts = []
    for q in e["unconstrained"]["per_prediction"]:
        tag = "fixed" if q["time_s"] in fixed else "unconstrained only"
        res = (f"GT {q['nearest_gt_s']:.1f} s ({q['offset_s']:+.1f})" if q["match_5s"] else "no GT boundary within 5 s")
        conf = f"conf {q['confidence']:.2f}" if q["confidence"] is not None else ""
        cuts.append((q["time_s"], q["match_5s"], f"CUT {q['time_s']:.1f} s  {conf}  [{tag}]  {res}",
                     "Agent: " + trans_txt.get(q["time_s"], "")))
    trans = [(g, f"GT boundary {g:.1f} s: {gt[j]['step']} -> {gt[j + 1]['step']}") for j, g in enumerate(gtb)]
    cache = {}

    def cached(key, fn):
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    cap = cv2.VideoCapture(str(Path("data") / real / "raw" / f"{real}.mp4"))
    stills = [float(x) for x in os.environ.get("STILLS", "").split(",") if x]
    enc = None if stills else subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out / "review_A2_note_steps.mp4")], stdin=subprocess.PIPE)
    frame, i, todo = np.empty_like(canvas), 0, sorted(stills)
    while True:
        if stills:
            if not todo:
                break
            i = round(todo.pop(0) * FPS)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            break
        t = i / FPS
        np.copyto(frame, canvas)
        frame[TOP + 2:TOP + VH - 2, 2:VW - 2] = cv2.cvtColor(cv2.resize(bgr, (VW - 4, VH - 4), interpolation=cv2.INTER_AREA),
                                                             cv2.COLOR_BGR2RGB)
        si = next(j for j, s in enumerate(segs) if s["start_s"] <= t < s["end_s"] or j == len(segs) - 1)
        s = segs[si]
        txt = s.get("note_correspondence", "")
        active = set(s.get("note_steps", []))
        frame[TOP:TOP + VH, VW:W] = cached(("steps", si), lambda: steps_panel(
            steps, status, active, "preparation" in txt.lower(), not active and "preparation" not in txt.lower()))
        frame[CAP_Y:CAP_Y + CAP_H, 0:W] = cached(("cap", si), lambda: text_panel(W, CAP_H, [
            (f"A2 fixed segment {si + 1}/{len(segs)}  ({s['start_s']:.0f}-{s['end_s']:.0f} s)   Note: {txt}", 19, True, ORANGE),
            ("Agent: " + s.get("text", ""), 16, False, (205, 205, 205))]))
        for tc, hit, msg, why in cuts:
            if -1.0 <= t - tc <= 2.5:
                frame[TOP + 2:TOP + 74, 2:VW - 2] = cached(("cut", tc), lambda msg=msg, why=why, hit=hit: text_panel(
                    VW - 4, 72, [(msg, 18, True, (20, 20, 20)), (why, 15, False, (25, 25, 25))], bg=GREEN if hit else RED))
                if 0 <= t - tc <= 0.6:
                    cv2.rectangle(frame, (2, TOP + 2), (VW - 3, TOP + VH - 3), YELLOW, 8)
        for g, msg in trans:
            if -1.0 <= t - g <= 2.5:
                frame[TOP + VH - 44:TOP + VH - 2, 2:VW - 2] = cached(("gt", g), lambda msg=msg: text_panel(
                    VW - 4, 42, [(msg, 18, True, (15, 15, 15))], bg=(150, 230, 170)))
        step = next(x["step"] for x in gt if x["start_s"] <= t < x["end_s"] or x is gt[-1])
        frame[6:42, 1100:W - 10] = cached(("now", step), lambda: text_panel(
            W - 1110, 36, [(f"Ground truth now: {step}", 18, True, (150, 230, 170))], bg=BG))
        cv2.putText(frame, f"t = {t:6.1f} s   {int(t // 60)}:{t % 60:04.1f}", (720, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(frame, (x_of(t, T), TL_Y0 - 6), (x_of(t, T), y_end - ROW_GAP + 4), (255, 255, 255), 2)
        if stills:
            Image.fromarray(frame).save(out / f"still_A2_{t:06.1f}.png")
            continue
        enc.stdin.write(frame.tobytes())
        i += 1
    if stills:
        return
    enc.stdin.close()
    enc.wait()
    print(f"{i} frames -> {out / 'review_A2_note_steps.mp4'}")


if __name__ == "__main__":
    main()
