"""Side-by-side review video of two blind segmentations against the ground truth (local only; no audio).

    conda run -n tis_seg python experiments/blind_segmentation/render_blind_review.py case_B A1_semantic A2_note_guided
    -> outputs/<case>/evaluation/blind_v1/review_side_by_side.mp4   (needs evaluate_blind.py first)

Left pane = first configuration, right pane = second; same video frame in both. Each pane shows the agent's
current fixed-budget segment (and, for note-guided runs, its note-step correspondence) and flashes at every
predicted cut (unconstrained set; tagged fixed / unconstrained only; TP/FP at +/-5 s). Green banner = GT boundary.
Bottom: timelines for GT and both configurations (fixed and unconstrained), ticks green = within 5 s of a GT
boundary, red = not; white playhead.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
PW, PH, TOP = 960, 540, 48
CAP_Y, CAP_H = TOP + PH, 200
TL_X0, TL_X1, TL_Y0, ROW_H, ROW_GAP = 250, 1890, 800, 30, 12
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BLIND = Path("agentic_segmentation_blind")
COL = {0: (88, 166, 255), 1: (255, 166, 77)}           # pane colours (RGB)
GREEN, RED, YELLOW, BG = (80, 210, 120), (235, 80, 80), (255, 225, 60), (22, 22, 26)
SHORT = {"Local Anesthesia": "Local anesth.", "Decongestion": "Decong.", "Removal of Middle Turbinate": "Mid. turb.",
         "Cutting Uncinate": "Cut unc.", "Removal of Upper Uncinate": "Upper uncinate",
         "Maxillary Antrostomy opening": "Max. antr.", "Maxillary Antrastomy opening": "Max. antr.",
         "Removal of Lower Uncinate": "Lower unc.", "Removal of Bulla Lamella": "Bulla lamella",
         "Removal of Basal Lamella of Middle Turbinate": "Basal lamella of middle turbinate",
         "Removal of Superior Turbinate": "Superior turbinate"}
GT_COLS = [(70, 90, 110), (95, 80, 120), (60, 110, 95), (120, 95, 70), (80, 105, 130), (125, 75, 95),
           (90, 120, 75), (110, 110, 70), (75, 95, 125), (120, 85, 110), (85, 115, 115)]


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def x_of(t, T):
    return int(TL_X0 + (TL_X1 - TL_X0) * t / T)


def text_panel(w, h, lines, bg=(32, 32, 38), border=None):
    """lines: [(text, size, bold, rgb)] -> RGB array; long lines wrapped to the width."""
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    y = 8
    for txt, size, bold, rgb in lines:
        f = font(size, bold)
        per = max(20, int((w - 24) / (size * 0.56)))
        for part in textwrap.wrap(txt, per) or [""]:
            if y + size > h - 4:
                break
            d.text((12, y), part, font=f, fill=rgb)
            y += int(size * 1.3)
    if border:
        d.rectangle([0, 0, w - 1, h - 1], outline=border, width=3)
    return np.asarray(im)


def static_canvas(ev, names, preds, T):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((14, 10), f"{ev['case_alias']} - blind segmentation review", font=font(22, True), fill=(230, 230, 230))
    for k, n in enumerate(names):
        d.rectangle([k * PW, TOP, (k + 1) * PW - 1, TOP + PH - 1], outline=COL[k], width=2)
    rows = [("Ground truth", None)] + [(f"{n.split('_')[0]} {kind}", (k, kind)) for k, n in enumerate(names)
                                       for kind in ("fixed", "unconstrained")]
    gt, gtb = ev["gt_steps"], ev["gt_boundaries_s"]
    for r, (label, key) in enumerate(rows):
        y = TL_Y0 + r * (ROW_H + ROW_GAP)
        d.text((14, y + 4), label, font=font(18, True), fill=(220, 220, 220) if key is None else COL[key[0]])
        if key is None:
            for i, s in enumerate(gt):
                xa, xb = x_of(s["start_s"], T), x_of(s["end_s"], T)
                d.rectangle([xa, y, xb, y + ROW_H], fill=GT_COLS[i % len(GT_COLS)])
                lab = SHORT.get(s["step"], s["step"])
                f = font(13)
                while lab and d.textlength(lab, font=f) > xb - xa - 6:
                    lab = lab[:-1]
                d.text((xa + 3, y + 7), lab, font=f, fill=(240, 240, 240))
            continue
        k, kind = key
        p = preds[k][kind]
        edges = [0.0, *p["boundaries_s"], T]
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            base = np.array(COL[k]) * (0.45 if i % 2 else 0.3)
            d.rectangle([x_of(a, T), y, x_of(b, T), y + ROW_H], fill=tuple(int(v) for v in base))
            seg = p["segments"][i]
            if seg.get("note_steps") is not None:
                lab = "/".join(map(str, seg["note_steps"])) or "-"
                f = font(13)
                if d.textlength(lab, font=f) < x_of(b, T) - x_of(a, T) - 4:
                    d.text((x_of(a, T) + 3, y + 7), lab, font=f, fill=(245, 245, 245))
        for q in p["per_prediction"]:
            x = x_of(q["time_s"], T)
            d.rectangle([x - 2, y - 3, x + 2, y + ROW_H + 3], fill=GREEN if q["match_5s"] else RED)
    y_end = TL_Y0 + len(rows) * (ROW_H + ROW_GAP)
    for g in gtb:
        x = x_of(g, T)
        for yy in range(TL_Y0 + ROW_H, y_end - ROW_GAP, 6):
            d.line([x, yy, x, yy + 3], fill=(150, 230, 170), width=1)
    for s in range(0, int(T) + 1, 30):
        x = x_of(s, T)
        d.line([x, y_end - 6, x, y_end], fill=(150, 150, 150))
        d.text((x - 12, y_end + 1), f"{s // 60}:{s % 60:02d}", font=font(13), fill=(170, 170, 170))
    d.text((14, y_end + 24), "ticks: green = within 5 s of a GT boundary, red = not; dashed = GT boundaries; numbers = note steps",
           font=font(13), fill=(150, 150, 150))
    return np.asarray(im).copy(), y_end


def main():
    case, names = sys.argv[1], sys.argv[2:4]
    real = json.load(open(Path("agentic_segmentation_blind_admin/alias_map.json")))["alias_to_case"][case]
    out = Path("outputs") / real / "evaluation" / "blind_v1"
    ev = json.load(open(out / "evaluation.json"))
    T = ev["video_s"]
    preds = []
    for n in names:
        e = ev["configs"][n]
        raw = {k: json.load(open(BLIND / n / "predictions" / case / f"{case}_{k}.json")) for k in ("fixed", "unconstrained")}
        for k in raw:
            for s, rs in zip(e[k]["segments"], raw[k].get("segments", [])):
                s["text"] = " ".join(str(rs.get(f, "")) for f in ("initial_state", "activity_progression"))
        preds.append(e)
    canvas, y_end = static_canvas(ev, names, preds, T)
    gt, gtb = ev["gt_steps"], ev["gt_boundaries_s"]
    cache = {}

    def cached(key, fn):
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    cuts = []
    for k, e in enumerate(preds):
        fixed = set(e["fixed"]["boundaries_s"])
        for q in e["unconstrained"]["per_prediction"]:
            tag = "fixed" if q["time_s"] in fixed else "unconstrained only"
            res = (f"matches GT {q['nearest_gt_s']:.1f} s ({q['offset_s']:+.1f})" if q["match_5s"]
                   else f"no GT boundary within 5 s (nearest {q['nearest_gt_s']:.1f}, {q['offset_s']:+.1f})")
            conf = f"conf {q['confidence']:.2f}" if q["confidence"] is not None else ""
            cuts.append((k, q["time_s"], f"CUT {q['time_s']:.1f} s  {conf}  [{tag}]  {res}", q["match_5s"]))
    trans = [(g, f"GT boundary {g:.1f} s: {gt[j]['step']} -> {gt[j + 1]['step']}") for j, g in enumerate(gtb)]

    cap = cv2.VideoCapture(str(Path("data") / real / "raw" / f"{real}.mp4"))
    stills = [float(x) for x in os.environ.get("STILLS", "").split(",") if x]   # layout check: PNGs only, no video
    enc = None if stills else subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "review_side_by_side.mp4")],
                           stdin=subprocess.PIPE)
    frame = np.empty_like(canvas)
    i = 0
    todo = sorted(stills)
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
        small = cv2.cvtColor(cv2.resize(bgr, (PW - 4, PH - 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        for k in range(2):
            frame[TOP + 2:TOP + PH - 2, k * PW + 2:(k + 1) * PW - 2] = small
            e = preds[k]["fixed"]
            si = next(j for j, s in enumerate(e["segments"]) if s["start_s"] <= t < s["end_s"] or j == len(e["segments"]) - 1)
            s = e["segments"][si]

            def caption(k=k, si=si, s=s):
                head = f"{names[k]}  -  fixed segment {si + 1}/{len(e['segments'])}  ({s['start_s']:.0f}-{s['end_s']:.0f} s)"
                lines = [(head, 20, True, COL[k])]
                if "note_correspondence" in s:
                    lines.append(("Note: " + s["note_correspondence"], 17, True, (235, 235, 235)))
                lines.append(("Agent: " + s.get("text", ""), 16, False, (200, 200, 200)))
                return text_panel(PW, CAP_H, lines)
            frame[CAP_Y:CAP_Y + CAP_H, k * PW:(k + 1) * PW] = cached(("cap", k, si), caption)
            for kk, tc, msg, hit in cuts:
                if kk == k and -1.0 <= t - tc <= 2.0:
                    frame[TOP + 2:TOP + 46, k * PW + 2:(k + 1) * PW - 2] = cached(("cut", k, tc), lambda msg=msg, hit=hit: text_panel(
                        PW - 4, 44, [(msg, 18, True, (20, 20, 20))], bg=GREEN if hit else RED))
                    if 0 <= t - tc <= 0.6:
                        cv2.rectangle(frame, (k * PW + 2, TOP + 2), ((k + 1) * PW - 3, TOP + PH - 3), YELLOW, 8)
        for g, msg in trans:
            if -1.0 <= t - g <= 2.0:
                frame[TOP + PH - 44:TOP + PH - 2, 2:W - 2] = cached(("gt", g), lambda msg=msg: text_panel(
                    W - 4, 42, [(msg, 19, True, (15, 15, 15))], bg=(150, 230, 170)))
        step = next(s["step"] for s in gt if s["start_s"] <= t < s["end_s"] or s is gt[-1])
        frame[6:42, 1100:W - 10] = cached(("now", step), lambda step=step: text_panel(
            W - 1110, 36, [(f"Ground truth now: {step}", 18, True, (150, 230, 170))], bg=BG))
        cv2.putText(frame, f"t = {t:6.1f} s   {int(t // 60)}:{t % 60:04.1f}", (560, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        x = x_of(t, T)
        cv2.line(frame, (x, TL_Y0 - 6), (x, y_end - ROW_GAP + 4), (255, 255, 255), 2)
        if stills:
            Image.fromarray(frame).save(out / f"still_{t:06.1f}.png")
            continue
        enc.stdin.write(frame.tobytes())
        i += 1
    if stills:
        return
    enc.stdin.close()
    enc.wait()
    print(f"{i} frames -> {out / 'review_side_by_side.mp4'}")


if __name__ == "__main__":
    main()
