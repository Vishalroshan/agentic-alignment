"""Minimal review video for a note-guided run: video, operative-note steps (current ones highlighted), and
GT / fixed / unconstrained bands. No captions or banners; a short yellow flash marks each predicted cut.

    conda run -n tis_seg python experiments/blind_segmentation/render_blind_note_steps_clean.py case_B A2_note_guided
    -> outputs/<case>/evaluation/blind_v1/review_A2_note_steps_clean.mp4   (needs evaluate_blind.py first)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_blind_review import BG, BLIND, GT_COLS, SHORT, YELLOW, font  # noqa: E402

W, H, FPS = 1920, 1080, 30
VW, VH = 1280, 720
TL_X0, TL_X1, TL_Y0, ROW_H, ROW_GAP = 250, 1890, 758, 54, 26
ORANGE = (255, 166, 77)


def x_of(t, T):
    return int(TL_X0 + (TL_X1 - TL_X0) * t / T)


def steps_panel(steps, active, prep):
    im = Image.new("RGB", (W - VW, VH), (30, 30, 36))
    d = ImageDraw.Draw(im)
    d.text((16, 14), "Operative-note steps", font=font(24, True), fill=(235, 235, 235))
    y = 62
    for num, name, on in [("P", "Preparation", prep)] + [(str(i + 1), s, (i + 1) in active) for i, s in enumerate(steps)]:
        if on:
            d.rectangle([8, y - 6, W - VW - 10, y + 38], fill=(120, 75, 30), outline=ORANGE, width=2)
        d.text((18, y), num, font=font(22, True), fill=ORANGE if on else (140, 140, 140))
        d.text((62, y + 2), name, font=font(19, on), fill=(250, 250, 250) if on else (185, 185, 185))
        y += 54
    return np.asarray(im)


def main():
    case, name = sys.argv[1], sys.argv[2]
    real = json.load(open(Path("agentic_segmentation_blind_admin/alias_map.json")))["alias_to_case"][case]
    out = Path("outputs") / real / "evaluation" / "blind_v1"
    ev = json.load(open(out / "evaluation.json"))
    T, gt, gtb, e = ev["video_s"], ev["gt_steps"], ev["gt_boundaries_s"], ev["configs"][name]
    note = json.load(open(BLIND / name / case / "operative_note" / "steps_from_note.json"))
    steps = [s.get("step_name") or s.get("name") for s in note["steps"]]
    segs = e["fixed"]["segments"]

    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    rows = [("Ground truth", None), ("A2 fixed", "fixed"), ("A2 unconstrained", "unconstrained")]
    for r, (label, kind) in enumerate(rows):
        y = TL_Y0 + r * (ROW_H + ROW_GAP)
        d.text((14, y + 15), label, font=font(20, True), fill=(225, 225, 225) if kind is None else ORANGE)
        if kind is None:
            for i, s in enumerate(gt):
                xa, xb = x_of(s["start_s"], T), x_of(s["end_s"], T)
                d.rectangle([xa, y, xb, y + ROW_H], fill=GT_COLS[i % len(GT_COLS)])
                lab, f = SHORT.get(s["step"], s["step"]), font(15)
                while lab and d.textlength(lab, font=f) > xb - xa - 6:
                    lab = lab[:-1]
                d.text((xa + 4, y + 17), lab, font=f, fill=(240, 240, 240))
            continue
        p = e[kind]
        edges = [0.0, *p["boundaries_s"], T]
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            d.rectangle([x_of(a, T), y, x_of(b, T), y + ROW_H],
                        fill=tuple(int(v) for v in np.array(ORANGE) * (0.45 if i % 2 else 0.3)))
            lab, f = "/".join(map(str, p["segments"][i].get("note_steps", []))) or "-", font(16, True)
            if d.textlength(lab, font=f) < x_of(b, T) - x_of(a, T) - 4:
                d.text((x_of(a, T) + 4, y + 16), lab, font=f, fill=(245, 245, 245))
        for q in p["boundaries_s"]:
            d.rectangle([x_of(q, T) - 2, y - 3, x_of(q, T) + 2, y + ROW_H + 3], fill=(245, 245, 245))
    y_end = TL_Y0 + len(rows) * (ROW_H + ROW_GAP)
    for g in gtb:
        for yy in range(TL_Y0 + ROW_H, y_end - ROW_GAP, 7):
            d.line([x_of(g, T), yy, x_of(g, T), yy + 3], fill=(150, 230, 170), width=1)
    for s in range(0, int(T) + 1, 30):
        d.line([x_of(s, T), y_end - 8, x_of(s, T), y_end - 2], fill=(150, 150, 150))
        d.text((x_of(s, T) - 14, y_end), f"{s // 60}:{s % 60:02d}", font=font(15), fill=(170, 170, 170))
    canvas = np.asarray(im).copy()
    cuts = e["unconstrained"]["boundaries_s"]
    cache = {}

    cap = cv2.VideoCapture(str(Path("data") / real / "raw" / f"{real}.mp4"))
    stills = [float(x) for x in os.environ.get("STILLS", "").split(",") if x]
    enc = None if stills else subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out / "review_A2_note_steps_clean.mp4")], stdin=subprocess.PIPE)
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
        frame[0:VH, 0:VW] = cv2.cvtColor(cv2.resize(bgr, (VW, VH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        si = next(j for j, s in enumerate(segs) if s["start_s"] <= t < s["end_s"] or j == len(segs) - 1)
        if si not in cache:
            s = segs[si]
            cache[si] = steps_panel(steps, set(s.get("note_steps", [])), "preparation" in s.get("note_correspondence", "").lower())
        frame[0:VH, VW:W] = cache[si]
        if any(0 <= t - c <= 0.5 for c in cuts):
            cv2.rectangle(frame, (3, 3), (VW - 4, VH - 4), YELLOW, 6)
        cv2.line(frame, (x_of(t, T), TL_Y0 - 8), (x_of(t, T), y_end - ROW_GAP + 6), (255, 255, 255), 2)
        if stills:
            Image.fromarray(frame).save(out / f"still_clean_{t:06.1f}.png")
            continue
        enc.stdin.write(frame.tobytes())
        i += 1
    if stills:
        return
    enc.stdin.close()
    enc.wait()
    print(f"{i} frames -> {out / 'review_A2_note_steps_clean.mp4'}")


if __name__ == "__main__":
    main()
