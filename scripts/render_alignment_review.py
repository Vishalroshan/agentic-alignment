"""Review video of the Qwen procedural alignment (dp:vjepa+dino configurations only), in the layout of the Claude
review videos: recording top-left, operative-note steps on the right (steps assigned at the playhead highlighted, with
the rows that assign them), one orange row per configuration and stage below (step number per group, '?' = ambiguous,
'-' = unmatched; white tick = group boundary), yellow flash at each refined cut. No ground truth. The .srt sidecar has
per-clip details. Reads the frozen outputs only.

    python3 scripts/render_alignment_review.py case_a   # -> outputs/<case>/procedural_alignment/review_v1/
    python3 scripts/render_alignment_review.py case_a v2   # run v2 -> review_v2/ (rows for the configs it has)
    PRED=<opus workspace>/predictions python3 scripts/render_alignment_review.py case_a v2
        # Opus predictions (same schema), notes run v2 -> review_v2_opus/
    FINAL_FIXED=1 ... (either form above)   # external-review variant: only the final 1-segment-per-step row,
        # plain-language labels -> <case>_<model>_alignment_review_final_fixed.{mp4,srt}
    STILLS=12,200 python3 scripts/render_alignment_review.py case_a   # PNG stills instead of the video
"""
import json, os, pathlib, re, subprocess, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CASE, RUN = sys.argv[1], (sys.argv[2:] or ["v1"])[0]
R = pathlib.Path(__file__).resolve().parents[1]
O = R / "outputs" / CASE
PRED = pathlib.Path(os.environ["PRED"]).expanduser() if "PRED" in os.environ else None
SRC, MODEL = (PRED, "opus") if PRED else (O / f"procedural_alignment/{RUN}", "qwen")
OUT = O / "procedural_alignment" / f"review_{RUN}{'_opus' if PRED else ''}"
DP = "dp:vjepa+dino"
CONF = {c["id"]: c for c in json.load(open(SRC / "final_segmentation.json"))["configs"]}
NOTES_RUN = json.load(open(SRC / "manifest.json")).get("notes_run", RUN if PRED else "v1")
PREFIX = {f"{DP}+original": ("O", "original"), f"{DP}+v2": ("V", "V2 notes"),
          f"{DP}+original+fixed": ("F", "1 segment/step"), f"{DP}+v2+fixed": ("W", "V2 1 seg/step"),
          f"{DP}+original_v2": ("O", "original"), f"{DP}+original_v2+fixed": ("F", "1 segment/step")}  # Opus v2 ids
ROWS = {PREFIX[c][0] + st[0]: (c, st, f"{PREFIX[c][1]}  {'initial' if st == 'initial' else 'refined'}")  # tag -> (config, stage, label)
        for c in CONF if c in PREFIX for st in ("initial", "final")}
FF = os.environ.get("FINAL_FIXED") == "1"
if FF:
    ROWS = {t: (c, st, "1 segment per step") for t, (c, st, _) in ROWS.items() if t == "Ff"}
    assert ROWS, "FINAL_FIXED: no +fixed configuration in this run"
SUFFIX = "_final_fixed" if FF else ""
if PRED:  # model id as logged in the Claude Code session transcript of the workspace
    tr = pathlib.Path.home() / ".claude/projects" / ("-" + str(PRED.parent).strip("/").replace("/", "-").replace("_", "-"))
    ids = sorted({m for f in tr.glob("*.jsonl") for m in re.findall(r'"model":"(claude-[^"]+)"', f.read_text())})
    MODEL_NAME = f"Claude Opus ({', '.join(ids) or 'model id not logged'})"
else:
    MODEL_NAME = json.load(open(SRC / "manifest.json"))["model"]["label"]
W, H, FPS, VW, VH = 1920, 1080, 30, 1280, 720
TL_X0, TL_X1, TL_Y0, ROW_H, ROW_GAP = 250, 1890, 758, 44, 18
BG, ORANGE, YELLOW = (22, 22, 26), (255, 166, 77), (255, 225, 60)
font = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)

steps = [(s["step_id"], s["step_name"]) for s in json.load(open(O / f"note_steps/{NOTES_RUN}/steps_reviewed.json"))["steps"]]
STEP_H = min(58, (VH - 70) // len(steps))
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
            d.rectangle([8, y - 6, W - VW - 10, y + STEP_H - 12], fill=(120, 75, 30), outline=ORANGE, width=2)
        d.text((18, y), str(sid), font=font(22, True), fill=ORANGE if on else (140, 140, 140))
        f = font(17, on)
        while d.textlength(name, font=f) > W - VW - 80:
            name = name[:-2] + "…"
        d.text((62, y + 2), name, font=f, fill=(250, 250, 250) if on else (185, 185, 185))
        if on and not FF:
            d.text((62, y + 24), " ".join(active[sid]), font=font(14, True), fill=ORANGE)
        y += STEP_H
    return np.asarray(im)


# ---- static canvas: one row per configuration and stage ----
im = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(im)
d.text((14, TL_Y0 - 34), f"{MODEL_NAME}: operative-note steps aligned to the video" if FF else
       f"{MODEL.capitalize()} procedural alignment, start {DP}", font=font(16, True), fill=(200, 200, 200))
for r, tag in enumerate(ROWS):
    y = TL_Y0 + r * (ROW_H + ROW_GAP)
    d.text((14, y + 3), "Final alignment" if FF else tag, font=font(18, True), fill=ORANGE)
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
LEGEND = [f"How this was made: the video was first cut automatically into groups of consecutive clips (V-JEPA and DINO image "
          f"features); the model then merged or split groups once, using text descriptions of the clips.",
          f"Each of the {len(steps)} operative-note steps (right) was then given exactly one continuous stretch of video, in the "
          f"order the note lists them; the band shows these {len(steps)} stretches.",
          "Numbers = note step; '?' = the model marked this assignment as uncertain; white tick and yellow frame flash = start "
          "of the next step. The highlighted step on the right is the one assigned at the playhead. No ground truth is shown.",
          "Stretches too short to fit their number are left unlabelled; the step list on the right still highlights them during playback."] if FF else [
          "numbers = note step, '?' = ambiguous, '-' = unmatched (grey); white tick = group boundary; "
          "yellow flash = cut added by the refinement"]
for k, line in enumerate(LEGEND):
    d.text((14, y_end + 24 + 22 * k), line, font=font(15 if FF else 13), fill=(185, 185, 185) if FF else (150, 150, 150))
canvas = np.asarray(im).copy()
cuts = sorted({g["recording_start_s"] for tag in ROWS if tag[1] == "f" for g in segs[tag][1:]}
              - {g["recording_start_s"] for tag in ROWS if tag[1] == "i" for g in segs[tag][1:]})  # cuts the refinement added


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
        lines.append(f"Final alignment: {st.replace('(ambiguous)', '(uncertain)')}" if FF else f"{tag} [{g['key'] if g else '-'}] {st}")
    cues.append(f"{n}\n{ts(c['rec_start_s'])} --> {ts(c['rec_end_s'])}\n" + "\n".join(lines) + "\n")
(OUT / f"{CASE}_{MODEL}_alignment_review{SUFFIX}.srt").write_text("\n".join(cues))

# ---- frames ----
stills = sorted(float(x) for x in os.environ.get("STILLS", "").split(",") if x)
still_mode = bool(stills)
out = OUT / f"{CASE}_{MODEL}_alignment_review{SUFFIX}.mp4"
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
        Image.fromarray(frame).save(OUT / f"still{SUFFIX}_{t:06.1f}.png")
        continue
    enc.stdin.write(frame.tobytes())
    i += 1
if enc:
    enc.stdin.close(); enc.wait()
    print(f"{i} frames -> {out}")
