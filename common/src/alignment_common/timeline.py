"""Legacy clip grouping and processed-video coordinates."""
import os
import json
from .constants import FPS, MIN_UNIT_FRAMES
# ------------------------------------------------------------------ SMALL IO
def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_json(obj, path, indent=1):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=indent)


# ------------------------------------------------------- UNIT / CLIP BOOKKEEPING
def clip_lengths(masks_run):
    """Ordered [(clip_stem, n_frames)] for EVERY clip, from anchors.jsonl.

    anchors.jsonl, not clip_results.jsonl: the latter holds only clips that produced
    masks, and a clip with no instrument still occupies real time in the video.
    """
    rows = read_jsonl(os.path.join(masks_run, "anchors.jsonl"))
    out = {os.path.splitext(r["clip"])[0]: int(r.get("n_frames", 0)) for r in rows}
    return [(k, out[k]) for k in sorted(out)]


def build_units(masks_run, min_frames: int = MIN_UNIT_FRAMES):
    """-> [{"name", "clips": [stem...], "n_frames", "offsets", "lengths"}]

    Repeatedly absorbs any unit shorter than `min_frames` into the following unit;
    the last unit, having no successor, merges backwards instead. Absorbing into the
    NEXT clip beats the previous one -- a brief repositioning clip belongs with the
    work that follows it.
    """
    return units_from_lengths(clip_lengths(masks_run), min_frames)


def units_from_lengths(lens, min_frames: int = MIN_UNIT_FRAMES):
    """build_units for an explicit ordered [(stem, n_frames)] list."""
    units = [{"clips": [c], "n_frames": n} for c, n in lens]
    if not units:
        return []
    changed = True
    while changed and len(units) > 1:
        changed = False
        for i, u in enumerate(units):
            if u["n_frames"] >= min_frames:
                continue
            j = i + 1 if i + 1 < len(units) else i - 1
            a, b = min(i, j), max(i, j)
            units[a:b + 1] = [{"clips": units[a]["clips"] + units[b]["clips"],
                               "n_frames": units[a]["n_frames"] + units[b]["n_frames"]}]
            changed = True
            break
    by = {c: n for c, n in lens}
    for u in units:
        # Name a unit after its first clip so units still sort into video order.
        u["name"] = u["clips"][0]
        off, acc = [], 0
        for c in u["clips"]:
            off.append(acc)
            acc += by[c]
        u["offsets"] = off
        u["lengths"] = [by[c] for c in u["clips"]]
    return units


def locate(unit, gidx):
    """Global frame index within a unit -> (clip_stem, local frame index)."""
    for c, off, n in zip(unit["clips"], unit["offsets"], unit["lengths"]):
        if gidx < off + n:
            return c, gidx - off
    return unit["clips"][-1], unit["lengths"][-1] - 1


def summarise(units):
    n_merged = sum(1 for u in units if len(u["clips"]) > 1)
    return (f"{len(units)} units from {sum(len(u['clips']) for u in units)} clips "
            f"({n_merged} merged, shortest {min(u['n_frames'] for u in units)} frames)")


def unit_spans(cache_dir):
    """(name -> (start_frame, end_frame)) over merged units, from units.json.

    units.json lists units in video order with their frame counts, so the spans are a
    running sum. Returns (None, 0) when the cache has no unit manifest.
    """
    p = os.path.join(cache_dir, "units.json")
    if not os.path.exists(p):
        return None, 0
    spans, off = {}, 0
    for u in json.load(open(p)):
        n = int(u["n_frames"])
        spans[u["name"]] = (off, off + n - 1)
        off += n
    return spans, off


def source_clips(masks_run):
    """Ordered source clips with video-timeline spans, from anchors.jsonl only.

    anchors.jsonl holds n_frames for EVERY clip and clips tile the video in order, so
    a running sum gives each clip's span. Works for cases with no annotation.
    """
    if not os.path.exists(os.path.join(masks_run, "anchors.jsonl")):
        raise SystemExit(f"no anchors.jsonl under {masks_run}")
    return spans_from_lengths(clip_lengths(masks_run))


# ------------------------------------------------------- GENERIC TIMELINE (v1)
# timeline.json describes the processed video a trajectory was computed on, without
# masks or annotations:
#   schema_version 1, timeline "processed_video", fps 30.0,
#   sources [{"name": stem, "n_frames": int, optional "path"}] in playback order,
#   n_frames (= sum of sources), duration_s (= n_frames / fps),
#   source_offset_frames: processed frame 0 is this frame of the original recording
#   (0 when the processed video IS the recording). Optional free-form "provenance".
TIMELINE_FILE = "timeline.json"


def make_timeline(sources, source_offset_frames=0, **extra):
    sources = [dict(s, n_frames=int(s["n_frames"])) for s in sources]
    n = sum(s["n_frames"] for s in sources)
    tl = dict(schema_version=1, timeline="processed_video", fps=FPS, sources=sources,
              n_frames=n, duration_s=n / FPS, source_offset_frames=int(source_offset_frames),
              **extra)
    validate_timeline(tl)
    return tl


def validate_timeline(tl):
    if tl.get("schema_version") != 1 or tl.get("timeline") != "processed_video":
        raise ValueError("Unsupported timeline schema")
    if float(tl.get("fps", 0)) != FPS:
        raise ValueError(f"Timeline must be {FPS} FPS")
    src = tl.get("sources") or []
    names = [s.get("name") for s in src]
    if not src or len(set(names)) != len(names) or any(int(s["n_frames"]) <= 0 for s in src):
        raise ValueError("Timeline needs uniquely named sources with positive frame counts")
    if int(tl["n_frames"]) != sum(int(s["n_frames"]) for s in src):
        raise ValueError("Timeline n_frames != sum of sources")
    if int(tl.get("source_offset_frames", 0)) < 0:
        raise ValueError("Negative source offset")
    return tl


def timeline_from_masks_run(masks_run):
    return make_timeline([{"name": s, "n_frames": n} for s, n in clip_lengths(masks_run)],
                         provenance={"masks_run": os.path.abspath(masks_run)})


def load_timeline(path):
    with open(path) as fh:
        return validate_timeline(json.load(fh))


def timeline_lengths(tl):
    return [(s["name"], int(s["n_frames"])) for s in tl["sources"]]


def timeline_clips(tl):
    """source_clips() equivalent for a generic timeline."""
    return spans_from_lengths(timeline_lengths(tl))


def spans_from_lengths(lens):
    out, off = [], 0
    for i, (stem, n) in enumerate(lens):
        out.append({"clip": i, "name": stem, "start_frame": off,
                    "end_frame": off + n - 1, "start_s": off / FPS,
                    "end_s": (off + n) / FPS})
        off += n
    return out


