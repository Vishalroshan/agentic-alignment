"""Review video of the Qwen procedural alignment (dp:vjepa+dino configurations only), in the layout of the Claude
review videos: recording top-left, operative-note steps on the right (steps assigned at the playhead highlighted, with
the rows that assign them), one orange row per configuration and stage below (step number per group, '?' = ambiguous,
'-' = unmatched; white tick = group boundary), yellow flash at each refined cut. No ground truth. The .srt sidecar has
per-clip details. Reads the frozen outputs only.

    python3 scripts/render_alignment_review.py case_a   # -> outputs/<case>/procedural_alignment/review_v1/
    STILLS=12,200 python3 scripts/render_alignment_review.py case_a   # PNG stills instead of the video
"""
import json, os, pathlib, subprocess, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CASE = sys.argv[1]
R = pathlib.Path(__file__).resolve().parents[1]
O = R / "outputs" / CASE
OUT = O / "procedural_alignment" / "review_v1"
DP = "dp:vjepa+dino"
CONF = {c["id"]: c for c in json.load(open(O / "procedural_alignment/v1/final_segmentation.json"))["configs"]}
ROWS = {  # tag -> (config, stage, label)
    "Oi": (f"{DP}+original", "initial", "original  initial"), "Of": (f"{DP}+original", "final", "original  refined"),
    "Vi": (f"{DP}+v2", "initial", "V2 notes  initial"), "Vf": (f"{DP}+v2", "final", "V2 notes  refined")}
W, H, FPS, VW, VH = 1920, 1080, 30, 1280, 720
TL_X0, TL_X1, TL_Y0, ROW_H, ROW_GAP = 250, 1890, 758, 44, 18
BG, ORANGE, YELLOW = (22, 22, 26), (255, 166, 77), (255, 225, 60)
font = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)

steps = [(s["step_id"], s["step_name"]) for s in json.load(open(O / "note_steps/v1/steps_reviewed.json"))["steps"]]
name_of = dict(steps)
clips = [{**c, "rec_start_s": c["recording_start_frame"] / FPS, "rec_end_s": c["recording_end_frame"] / FPS}
         for c in json.load(open(O / "numerical_grouping/v1/microclip_index.json"))["clips"]]
segs = {t: CONF[c][st]["groups"] for t, (c, st, _) in ROWS.items()}
cap = cv2.VideoCapture(str(R / f"data/{CASE}/raw/{CASE}.mp4"))
T = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
assert abs(T - clips[-1]["rec_end_s"]) < 0.1, (T, clips[-1]["rec_end_s"])  # groups are placed in recording seconds
x_of = lambda t: int(TL_X0 + (TL_X1 - TL_X0) * t / T)
group_at = lambda r, t: next((g for g in segs[r] if g["recording_start_s"] <= t < g["recording_end_s"]), None)
label = lambda g: f"{g['step']}{'?' if g['ambiguous'] else ''}" if g["step"] else "-"


def steps_panel(active):  # active: {step_id: [row tags]}
    im = Image.new("RGB", (W - VW, VH), (30, 30, 36))
    d = ImageDraw.Draw(im)
    d.text((16, 14), "Operative-note steps", font=font(24, True), fill=(235, 235, 235))
    y = 62
    for sid, name in steps:
        on = sid in active
        if on:
            d.rectangle([8, y - 8, W - VW - 10, y + 44], fill=(120, 75, 30), outline=ORANGE, width=2)
        d.text((18, y), str(sid), font=font(22, True), fill=ORANGE if on else (140, 140, 140))
        f = font(17, on)
        while d.textlength(name, font=f) > W - VW - 80:
            name = name[:-2] + "…"
        d.text((62, y + 2), name, font=f, fill=(250, 250, 250) if on else (185, 185, 185))
        if on:
            d.text((62, y + 24), " ".join(active[sid]), font=font(14, True), fill=ORANGE)
        y += 58
    return np.asarray(im)


# ---- static canvas: one row per configuration and stage ----
im = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(im)
d.text((14, TL_Y0 - 34), f"Qwen procedural alignment, start {DP}", font=font(16, True), fill=(200, 200, 200))
for r, tag in enumerate(ROWS):
    y = TL_Y0 + r * (ROW_H + ROW_GAP)
    d.text((14, y + 3), tag, font=font(18, True), fill=ORANGE)
    d.text((14, y + 24), ROWS[tag][2], font=font(13), fill=(200, 200, 200))
    d.rectangle([TL_X0, y, TL_X1, y + ROW_H], fill=(40, 40, 46))
    for i, g in enumerate(segs[tag]):
        xa, xb = x_of(g["recording_start_s"]), x_of(g["recording_end_s"])
        col = np.array(ORANGE) * (0.45 if i % 2 else 0.3) if g["step"] else np.array((70, 70, 70))
        d.rectangle([xa, y, xb, y + ROW_H], fill=tuple(int(v) for v in col))
        lab, f = label(g), font(16, True)
        if d.textlength(lab, font=f) < xb - xa - 4:
            d.text((xa + 4, y + 12), lab, font=f, fill=(245, 245, 245))
        if i:
            d.rectangle([xa - 2, y - 3, xa + 2, y + ROW_H + 3], fill=(245, 245, 245))
y_end = TL_Y0 + len(ROWS) * (ROW_H + ROW_GAP)
for s in range(0, int(T) + 1, 30):
    d.line([x_of(s), y_end - 8, x_of(s), y_end - 2], fill=(150, 150, 150))
    d.text((x_of(s) - 14, y_end), f"{s // 60}:{s % 60:02d}", font=font(15), fill=(170, 170, 170))
d.text((14, y_end + 24), "numbers = note step, '?' = ambiguous, '-' = unmatched (grey); white tick = group boundary; "
       "yellow flash = cut added by the refinement", font=font(13), fill=(150, 150, 150))
canvas = np.asarray(im).copy()
cuts = sorted({g["recording_start_s"] for tag in ("Of", "Vf") for g in segs[tag][1:]}
              - {g["recording_start_s"] for tag in ("Oi", "Vi") for g in segs[tag][1:]})  # cuts the refinement added


# ---- subtitles sidecar: one cue per micro-clip, recording time ----
def ts(t):
    ms = int(round(t * 1000)); return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
OUT.mkdir(parents=True, exist_ok=True)
cues = []
for n, c in enumerate(clips, 1):
    lines = [f"{c['clip_id']}  {c['rec_start_s']:.1f}-{c['rec_end_s']:.1f} s"]
    for tag in ROWS:
        g = group_at(tag, (c["rec_start_s"] + c["rec_end_s"]) / 2)
        st = "unmatched" if not g or not g["step"] else f"step {g['step']} {name_of[g['step']]}" + (" (ambiguous)" if g["ambiguous"] else "")
        lines.append(f"{tag} [{g['key'] if g else '-'}] {st}")
    cues.append(f"{n}\n{ts(c['rec_start_s'])} --> {ts(c['rec_end_s'])}\n" + "\n".join(lines) + "\n")
(OUT / f"{CASE}_qwen_alignment_review.srt").write_text("\n".join(cues))

# ---- frames ----
stills = sorted(float(x) for x in os.environ.get("STILLS", "").split(",") if x)
still_mode = bool(stills)
out = OUT / f"{CASE}_qwen_alignment_review.mp4"
enc = None if still_mode else subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
     "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
     "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
frame, cache, i = np.empty_like(canvas), {}, 0
while not still_mode or stills:
    if still_mode:
        i = round(stills.pop(0) * FPS); cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, bgr = cap.read()
    if not ok:
        break
    t = i / FPS
    np.copyto(frame, canvas)
    frame[:VH, :VW] = cv2.cvtColor(cv2.resize(bgr, (VW, VH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    active = {}
    for tag in ROWS:
        g = group_at(tag, t)
        if g and g["step"]:
            active.setdefault(g["step"], []).append(tag)
    key = tuple(sorted((k, tuple(v)) for k, v in active.items()))
    if key not in cache:
        cache[key] = steps_panel(active)
    frame[:VH, VW:] = cache[key]
    if any(0 <= t - c <= 0.5 for c in cuts):
        cv2.rectangle(frame, (3, 3), (VW - 4, VH - 4), YELLOW, 6)
    cv2.line(frame, (x_of(t), TL_Y0 - 8), (x_of(t), y_end - ROW_GAP + 6), (255, 255, 255), 2)
    if still_mode:
        Image.fromarray(frame).save(OUT / f"still_{t:06.1f}.png")
        continue
    enc.stdin.write(frame.tobytes())
    i += 1
if enc:
    enc.stdin.close(); enc.wait()
    print(f"{i} frames -> {out}")
