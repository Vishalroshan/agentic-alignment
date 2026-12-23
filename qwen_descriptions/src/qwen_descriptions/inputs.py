"""Identical E1 / E2 / E3 inputs for every model, built from existing artifacts only.

Frames are the imported Run C anchor PNGs (outputs/<case>/anchor_frames/v1), cropped to the
square bounding box of the Run C view circle and resized to IMAGE_SIDE. E2 overlays outline the
union of discs (0.25 x view radius) around the anchor's activity tips, recovered exactly as in
dino_embeddings v2 (dino_embeddings.local.activity_points), clipped to the view. Nothing is
written to disk.
"""
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_SIDE = 448            # multiple of 28 (Qwen2-VL), 32 (Qwen3.5) and 14 (Hulu-Med)
ROI_FRAC = 0.25             # dino_embeddings v2 ROI radius (fraction of the view radius)
CONFIGS = ("E1", "E2", "E3")
HERE = Path(__file__).resolve().parents[2] / "experiments" / "vlm_comparison"
MANIFEST = HERE / "manifest.json"
PROMPT = HERE / "prompt.md"


def load_manifest(path=MANIFEST):
    return json.load(open(path))


def load_prompt(path=PROMPT):
    """{'E1': preamble, 'E2': ..., 'E3': ..., 'PROMPT': common prompt} from prompt.md."""
    text = open(path).read()
    return {k: v.strip() for k, v in re.findall(r"<!-- (\w+) -->\s*```text\n(.*?)```", text, re.S)}


class AnchorSource:
    """Anchor records, view circles and Run C runs of one case (cached)."""

    def __init__(self, case, outputs="outputs"):
        self.case, self.dir = case, Path(outputs) / case / "anchor_frames" / "v1"
        self.anchors = {a["anchor_id"]: a for a in json.load(open(self.dir / "anchors.json"))["anchors"]}
        self._runs = {}

    def run(self, run_dir):
        if run_dir not in self._runs:
            from dino_embeddings.local import load_run
            self._runs[run_dir] = load_run(run_dir)
        return self._runs[run_dir]

    def frame_and_overlay(self, anchor_id, side=IMAGE_SIDE):
        """(PIL frame, PIL overlay or None, activity source)."""
        from dino_embeddings.local import activity_points
        a = self.anchors[anchor_id]
        r = self.run(a["tracking"]["run_dir"])
        c = r["circle"]
        bgr = cv2.imread(str(self.dir / a["image"]))
        h, w = bgr.shape[:2]
        x0, y0 = int(round(c["cx"] - c["radius"])), int(round(c["cy"] - c["radius"]))
        s = int(round(2 * c["radius"]))
        pad = cv2.copyMakeBorder(bgr, s, s, s, s, cv2.BORDER_CONSTANT)            # view may touch the border
        crop = lambda im: cv2.resize(im[y0 + s:y0 + 2 * s, x0 + s:x0 + 2 * s], (side, side), interpolation=cv2.INTER_AREA)
        frame = crop(pad)
        tips, src = activity_points(r, a["tracking"]["ref_index"], a["proxy_frame"])
        overlay = None
        if len(tips):
            m = np.zeros((h, w), np.uint8)
            for x, y in tips:
                cv2.circle(m, (int(round(x)), int(round(y))), int(round(ROI_FRAC * c["radius"])), 255, -1)
            fov = np.zeros((h, w), np.uint8)
            cv2.circle(fov, (int(round(c["cx"])), int(round(c["cy"]))), int(round(c["radius"])), 255, -1)
            m = crop(cv2.copyMakeBorder(m & fov, s, s, s, s, cv2.BORDER_CONSTANT)) > 127
            ov = frame.copy()
            ov[m] = (0.75 * ov[m] + 0.25 * np.array([0, 255, 0])).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, (0, 255, 0), 2)
            overlay = Image.fromarray(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), overlay, src


def build(item, config, prompt, outputs="outputs", data_root="."):
    """Ordered content list [("text", str) | ("image", PIL) | ("video", path)] and an input summary."""
    if config == "E3":
        content = [("text", prompt["E3"].format(duration=item["duration_s"])),
                   ("video", os.path.abspath(os.path.join(data_root, item["video"]))), ("text", prompt["PROMPT"])]
        return content, {"config": "E3", "video": item["video"], "source_fps": item["fps"],
                         "source_frames": item["frames"], "duration_s": item["duration_s"]}
    src = AnchorSource(item["case"], outputs)
    content = [("text", prompt[config].format(n=len(item["anchors"])))]
    n_img, n_ov, sources = 0, 0, []
    for a in item["anchors"]:
        frame, overlay, s = src.frame_and_overlay(a["anchor_id"])
        sources.append(s)
        content += [("text", f"Frame {a['anchor_id']} (t = {a['clip_time_s']:.2f} s)"), ("image", frame)]
        n_img += 1
        if config == "E2" and overlay is not None:
            content += [("text", f"Frame {a['anchor_id']} (t = {a['clip_time_s']:.2f} s), activity overlay"),
                        ("image", overlay)]
            n_img += 1
            n_ov += 1
    content.append(("text", prompt["PROMPT"]))
    return content, {"config": config, "anchors": len(item["anchors"]), "images": n_img, "overlays": n_ov,
                     "image_side_px": IMAGE_SIDE, "activity_sources": sources}
