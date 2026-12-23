"""Timestamped visual observations of every event clip with Qwen3.5-9B (run in the vlm_qwen35 env).

    aa-qwen-describe --pilot                               # six review clips -> outputs/<case>/qwen_descriptions/pilot/
    aa-qwen-describe --cases case_b case_c case_a case_d   # every event      -> outputs/<case>/qwen_descriptions/v1/
    aa-qwen-describe --clips case_b/clip_029 --run pilot_v2   # selected events -> .../pilot_v2/

Inputs per event: the imported Run C anchor PNGs, unmodified; a supplementary start / end frame
(earliest / latest usable frame of the clip) when the anchors leave more than COVER_S uncovered; for
clips without anchors, FALLBACK_N frames spread evenly over the usable frames. Supplementary and
fallback frames are decoded from the clip and resized to the anchor (proxy) resolution; nothing is
written except observations.jsonl and manifest.json. Never read: operative notes, ground truth, V-JEPA
rankings. The model runner is the comparison experiment's (qwen_descriptions.infer.Qwen35).
Completed events are cached in observations.jsonl and skipped on the next run.
"""
import argparse
import hashlib
import json
import os
import statistics
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .inputs import load_prompt
from .report import parse

PROMPT_VERSION = "observe_v2"           # observe_v1 records (first pilot) remain readable by the report
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / f"{PROMPT_VERSION}.md"
CASES = ("case_b", "case_c", "case_a", "case_d")
PILOT = ("case_b/clip_005", "case_b/clip_029", "case_b/clip_069",
         "case_a/clip_021", "case_a/clip_053", "case_a/clip_054")
MAX_NEW_TOKENS = 4096       # per-frame JSON for up to MAX_FRAMES frames plus the temporal summary
MAX_FRAMES = 12             # per request (~880 tokens per 1280x720 image); longer events -> overlapping batches
COVER_S = 1.0               # anchors further than this from the first / last usable frame -> supplementary frame
FALLBACK_N = 5              # frames for clips without anchors
DARK = 20.0                 # usable: mean grey above this ...
SHARP_FRAC = 0.5            # ... and Laplacian variance >= this fraction of the clip median
TOP_KEYS = ("frames", "temporal")
FRAME_KEYS = ("tissue", "cavities_openings", "instrument", "blood", "visibility", "tissue_observable",
              "change_from_previous")
TEMPORAL_KEYS = ("observed_changes", "possible_explanations", "persistent_structures", "camera_movement", "activity",
                 "uncertainties")
ACTIVITY_KEYS = ("interaction_region", "actions", "progression", "same_structure_focus")
CLAIMS = (("temporal", "observed_changes"), ("temporal", "possible_explanations"),
          ("temporal", "persistent_structures"), ("temporal", "activity", "actions"))
ENUMS = {("frames", "blood"): {"none", "minor", "moderate", "heavy"},
         ("frames", "tissue_observable"): {"yes", "partly", "no"},
         ("temporal", "camera_movement"): {"none_apparent", "possible", "likely"},
         ("temporal", "possible_explanations", "type"): {"camera_movement", "displacement", "removal", "creation",
                                                         "bleeding", "instrument_occlusion", "other"},
         ("temporal", "activity", "actions", "action"): {"contact", "grasping", "pulling", "cutting", "suction",
                                                         "removal", "other"},
         ("temporal", "activity", "actions", "certainty"): {"apparent", "clear"},
         ("temporal", "activity", "same_structure_focus"): {"yes", "no", "unclear"}}


# ---------------------------------------------------------------- inputs

def case_events(case, outputs="outputs"):
    """{clip: (surgery start frame, n frames)} with the arithmetic anchor_frames used for the anchors."""
    tc = json.load(open(f"{outputs}/timeline_checks/v1/{case}.json"))
    off = int(json.load(open(f"{outputs}/{case}/vjepa/v1/timeline.json"))["source_offset_frames"])
    clips = [os.path.splitext(c["clip"])[0] for c in tc["per_clip"]]
    lengths = [int(c["decoded_frames"]) for c in tc["per_clip"]]
    starts = int(tc["global_offset_frames"]) - off + np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    return {c: (int(s), n) for c, s, n in zip(clips, starts, lengths)}, float(tc["clip_fps"][0])


def frame_stats(video):
    """(mean grey, Laplacian variance) of every decoded frame, at 320x180."""
    cap, out = cv2.VideoCapture(video), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        out.append((float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())))
    cap.release()
    return np.array(out).reshape(-1, 2)


def usable(stats):
    return (stats[:, 0] > DARK) & (stats[:, 1] >= SHARP_FRAC * np.median(stats[:, 1]))


def plan_frames(anchor_frames, ok, fps):
    """[(clip frame, source)] in time order, and the first / last usable frame.

    Anchors (sorted) plus 'supplementary_start' / 'supplementary_end' when they leave more than COVER_S
    of usable video uncovered; without anchors, FALLBACK_N 'fallback' frames spread over the usable frames."""
    idx = np.flatnonzero(ok)
    if not len(idx):                        # nothing passes the check: fall back to all frames (recorded)
        idx = np.arange(len(ok))
    first, last = int(idx[0]), int(idx[-1])
    if not anchor_frames:
        pick = sorted({int(idx[int(round(j))]) for j in np.linspace(0, len(idx) - 1, FALLBACK_N)})
        return [(f, "fallback") for f in pick], first, last
    plan = [(f, "run_c_anchor") for f in sorted(anchor_frames)]
    if plan[0][0] - first > COVER_S * fps:
        plan.insert(0, (first, "supplementary_start"))
    if last - plan[-1][0] > COVER_S * fps:
        plan.append((last, "supplementary_end"))
    return plan, first, last


def grab(video, frames, size):
    """{clip frame: RGB PIL image resized to size}, decoded sequentially."""
    cap, out, i, want = cv2.VideoCapture(video), {}, 0, set(frames)
    while want - out.keys():
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = Image.fromarray(cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    missing = want - out.keys()
    if missing:
        raise RuntimeError(f"{video}: could not decode frames {sorted(missing)}")
    return out


def event_inputs(case, clip, span, fps, anchors, adir, data="data"):
    """Frame records (provenance), the images sent to the model, event timing and coverage."""
    start, n = span
    video = f"{data}/{case}/clips/{clip}.mp4"
    stats = frame_stats(video)
    if len(stats) != n:
        raise RuntimeError(f"{video}: decoded {len(stats)} frames, timeline says {n}")
    ok = usable(stats)
    anchors = sorted(anchors, key=lambda a: a["clip_frame"])
    plan, first, last = plan_frames([a["clip_frame"] for a in anchors], ok, fps)
    size = Image.open(adir / anchors[0]["image"]).size if anchors else None
    it, frames = iter(anchors), []
    for k, (f, src) in enumerate(plan, 1):
        rec = {"label": f"F{k}", "source": src, "clip_frame": f, "clip_time_s": round(f / fps, 4),
               "surgery_frame": start + f, "surgery_time_s": round((start + f) / fps, 4), "usable": bool(ok[f])}
        if src == "run_c_anchor":
            a = next(it)
            if a["surgery_frame"] != start + f:
                raise RuntimeError(f"{a['anchor_id']}: surgery frame {a['surgery_frame']} != clip start {start} + {f}")
            rec.update(frame_id=a["anchor_id"], clip_time_s=a["clip_time_s"], surgery_time_s=a["surgery_time_s"],
                       image=str(adir / a["image"]), anchor_problems=a["problems"])
        else:
            rec.update(frame_id=f"{case}_{clip}_c{f:04d}", image=None)
        rec["video"] = video
        frames.append(rec)
    images = {k: Image.open(fr["image"]).convert("RGB") for k, fr in enumerate(frames) if fr["image"]}
    decode = {fr["clip_frame"]: k for k, fr in enumerate(frames) if not fr["image"]}
    if decode:
        size = size or case_image_size(adir)
        for f, im in grab(video, decode, size).items():
            images[decode[f]] = im
    anchor_times = [fr["clip_frame"] for fr in frames if fr["source"] == "run_c_anchor"]
    event = {"start_frame": start, "end_frame": start + n - 1, "n_frames": n, "fps": fps,
             "start_s": round(start / fps, 4), "end_s": round((start + n - 1) / fps, 4), "duration_s": round(n / fps, 4)}
    coverage = {"first_usable_clip_frame": first, "last_usable_clip_frame": last,
                "usable_frames": int(ok.sum()),
                "first_input_s": frames[0]["clip_time_s"], "last_input_s": frames[-1]["clip_time_s"],
                "anchors": len(anchor_times),
                "first_anchor_s": round(anchor_times[0] / fps, 4) if anchor_times else None,
                "last_anchor_s": round(anchor_times[-1] / fps, 4) if anchor_times else None,
                "supplementary_start": any(fr["source"] == "supplementary_start" for fr in frames),
                "supplementary_end": any(fr["source"] == "supplementary_end" for fr in frames),
                "fallback": not anchor_times}
    return frames, [images[k] for k in range(len(frames))], event, coverage


def case_image_size(adir):
    a = json.load(open(adir / "anchors.json"))["anchors"][0]
    return Image.open(adir / a["image"]).size


def batches(n, size=MAX_FRAMES):
    """Index lists of near-equal length <= size covering 0..n-1; consecutive batches share one frame."""
    k = max(1, -(-(n - 1) // (size - 1)))
    edges = np.linspace(0, n - 1, k + 1).round().astype(int)
    return [list(range(edges[j], edges[j + 1] + 1)) for j in range(k)] if n > size else [list(range(n))]


def content(frames, images, batch, duration, prompt):
    c = [("text", prompt["PREAMBLE"].format(n=len(batch), duration=duration))]
    if len(batch) < len(frames):
        c.append(("text", prompt["BATCH"].format(first=frames[batch[0]]["label"], last=frames[batch[-1]]["label"],
                                                 total=len(frames))))
    for i in batch:
        c += [("text", f"Frame {frames[i]['label']} (t = {frames[i]['clip_time_s']:.2f} s)"), ("image", images[i])]
    return c + [("text", prompt["PROMPT"])]


# ---------------------------------------------------------------- validation

def cited(o, path=""):
    """(path, label) for every string in a 'frames' list below the top level."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "frames" and path and isinstance(v, list):
                yield from ((f"{path}.frames", x) for x in v if isinstance(x, str))
            else:
                yield from cited(v, f"{path}.{k}" if path else k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from cited(v, f"{path}[{i}]")


def validate(obj, supplied):
    """(errors, warnings) of one parsed response; supplied = frame labels of the request, in order."""
    if obj is None:
        return ["response is not valid JSON"], []
    errors, warnings, labels = [], [], set(supplied)
    if [k for k in TOP_KEYS if k not in obj]:
        errors.append(f"missing top-level keys {[k for k in TOP_KEYS if k not in obj]}")
    seen = []
    for f in obj.get("frames") if isinstance(obj.get("frames"), list) else []:
        lab = f.get("frame") if isinstance(f, dict) else None
        if lab not in labels:
            errors.append(f"observation for an unsupplied frame {lab!r}")
            continue
        seen.append(lab)
        if [k for k in FRAME_KEYS if k not in f]:
            errors.append(f"{lab}: missing {[k for k in FRAME_KEYS if k not in f]}")
    if [lab for lab in supplied if lab not in seen]:
        errors.append(f"no observation for {[lab for lab in supplied if lab not in seen]}")
    if len(seen) != len(set(seen)):
        errors.append("duplicate frame observations")
    if seen != [lab for lab in supplied if lab in seen]:
        warnings.append("frame observations out of order")
    for name, node, keys in (("temporal", obj.get("temporal"), TEMPORAL_KEYS),
                             ("temporal.activity", (obj.get("temporal") or {}).get("activity")
                              if isinstance(obj.get("temporal"), dict) else None, ACTIVITY_KEYS)):
        if not isinstance(node, dict):
            errors.append(f"'{name}' is not an object")
        elif [k for k in keys if k not in node]:
            errors.append(f"{name}: missing {[k for k in keys if k not in node]}")
    errors += [f"{p} cites unsupplied frame {lab!r}" for p, lab in cited(obj) if lab not in labels]
    for path, allowed in ENUMS.items():
        warnings += [f"{'.'.join(path)}: {v!r} not in {sorted(allowed)}" for v in values(obj, *path) if v not in allowed]
    for path in CLAIMS:
        for entries in values(obj, *path):
            warnings += [f"{'.'.join(path)}: claim without cited frames" for e in
                         (entries if isinstance(entries, list) else []) if isinstance(e, dict) and not e.get("frames")]
    return errors, warnings


def values(obj, *path):
    """Values at a key path; a list on the way is expanded (activity.tissue_actions.action -> one per entry)."""
    nodes = [obj]
    for k in path:
        nodes = [x for n in nodes for x in (n if isinstance(n, list) else [n])]
        nodes = [n.get(k) for n in nodes if isinstance(n, dict)]
    return nodes


def assemble(rec, parsed):
    """Per-frame observations (first batch wins on the overlap frame) and one temporal observation per
    request, with frame labels resolved to frame IDs, event-relative and surgery times. Supporting
    evidence is collected from every claim that cites frames."""
    by_label = {f["label"]: f for f in rec["frames"]}
    times = lambda labs, k: [min(by_label[x][k] for x in labs), max(by_label[x][k] for x in labs)] if labs else None
    obs, temporal = {}, []
    for b, (batch, obj) in enumerate(zip(rec["batches"], parsed)):
        if obj is None:
            continue
        for f in obj.get("frames") or []:
            lab = f.get("frame") if isinstance(f, dict) else None
            if lab in by_label and lab not in obs:
                fr = by_label[lab]
                obs[lab] = {"label": lab, "frame_id": fr["frame_id"], "source": fr["source"],
                            "clip_time_s": fr["clip_time_s"], "surgery_time_s": fr["surgery_time_s"], "batch": b,
                            **{k: f.get(k) for k in FRAME_KEYS}}
        t = obj.get("temporal") if isinstance(obj.get("temporal"), dict) else {}
        evidence = []
        for path in CLAIMS:
            for entries in values(obj, *path):
                for e in entries if isinstance(entries, list) else []:
                    if isinstance(e, dict):
                        labs = [x for x in e.get("frames") or [] if x in by_label]
                        evidence.append({"from": ".".join(path[1:]), **{k: v for k, v in e.items() if k != "frames"},
                                         "frames": labs, "frame_ids": [by_label[x]["frame_id"] for x in labs],
                                         "interval_s": times(labs, "clip_time_s"),
                                         "surgery_interval_s": times(labs, "surgery_time_s")})
        labs = batch["labels"]
        temporal.append({"batch": b, "labels": labs, "frame_ids": [by_label[x]["frame_id"] for x in labs],
                         "interval_s": times(labs, "clip_time_s"), "surgery_interval_s": times(labs, "surgery_time_s"),
                         **{k: t.get(k) for k in TEMPORAL_KEYS}, "supporting_evidence": evidence})
    rec["frame_observations"] = [obs[f["label"]] for f in rec["frames"] if f["label"] in obs]
    rec["temporal_observations"] = temporal


# ---------------------------------------------------------------- run

def load_records(path):
    recs = {}
    if path.exists():
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                recs[r["clip"]] = r                 # last line wins (resumed / retried events)
    return recs


def observe_event(model, case, clip, span, fps, anchors, adir, prompt, sha, data):
    import torch
    t0 = time.time()
    rec = {"case": case, "clip": clip, "prompt_version": PROMPT_VERSION, "prompt_sha256": sha}
    try:
        frames, images, rec["event"], rec["coverage"] = event_inputs(case, clip, span, fps, anchors, adir, data)
        rec["frames"], rec["batches"], parsed = frames, [], []
        for b in batches(len(frames)):
            torch.cuda.reset_peak_memory_stats()
            text, gen_s, n_in, n_out, info = model(content(frames, images, b, rec["event"]["duration_s"], prompt),
                                                   max_new_tokens=MAX_NEW_TOKENS)
            obj, how = parse(text)
            errors, warnings = validate(obj, [frames[i]["label"] for i in b])
            if n_out >= MAX_NEW_TOKENS:
                errors.insert(0, f"hit max_new_tokens={MAX_NEW_TOKENS} (truncated)")
            parsed.append(obj)
            rec["batches"].append({"labels": [frames[i]["label"] for i in b], "raw_response": text, "json": how,
                                   "errors": errors, "warnings": warnings, "generate_s": round(gen_s, 2),
                                   "input_tokens": n_in, "output_tokens": n_out, "hit_max_tokens": n_out >= MAX_NEW_TOKENS,
                                   "image_resolution_px": info.get("image_resolution_px"),
                                   "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        assemble(rec, parsed)
        rec["status"] = "ok" if not any(b["errors"] for b in rec["batches"]) else "invalid"
    except Exception as e:                          # recorded, never hidden
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        torch.cuda.empty_cache()
    rec["total_s"] = round(time.time() - t0, 2)
    return rec


def manifest(case, run_name, recs, n_events, model_meta, sha, adir, data, outputs):
    ok = [r for r in recs if r["status"] != "failed"]
    frames = [f for r in ok for f in r["frames"]]
    bs = [b for r in ok for b in r["batches"]]
    count = lambda xs: {k: xs.count(k) for k in sorted(set(xs))}
    return {
        "schema_version": 1, "case": case, "run": run_name, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prompt": {"version": PROMPT_VERSION, "file": os.path.relpath(PROMPT_FILE), "sha256": sha},
        "model": model_meta,
        "input_rules": {
            "anchors": "imported Run C anchor PNGs (proxy resolution), unmodified",
            "supplementary": f"earliest / latest usable clip frame when the first / last anchor is more than {COVER_S} s away",
            "fallback": f"{FALLBACK_N} usable frames evenly spread over the clip (clips without anchors)",
            "usable_frame": f"mean grey > {DARK} and Laplacian variance >= {SHARP_FRAC} x clip median (320x180 grey)",
            "decoded_frames": "supplementary and fallback frames decoded from the clip, resized (INTER_AREA) to the anchor resolution",
            "requests": f"one per event; more than {MAX_FRAMES} frames -> batches of <= {MAX_FRAMES} overlapping by one frame",
            "frame_labels": "F1..Fn in time order; times shown to the model are seconds from the clip start",
            "overlays": False, "video": False},
        "provenance": {"anchors": str(adir / "anchors.json"), "clips": f"{data}/{case}/clips",
                       "timeline_check": f"{outputs}/timeline_checks/v1/{case}.json",
                       "surgery_timeline_offset": f"{outputs}/{case}/vjepa/v1/timeline.json (source_offset_frames only)",
                       "not_read": ["operative notes", "ground-truth step labels", "V-JEPA candidate rankings"]},
        "coverage": {"events_in_case": n_events, "events_recorded": len(recs),
                     "status": count([r["status"] for r in recs]),
                     "with_anchors": sum(not r["coverage"]["fallback"] for r in ok),
                     "fallback": sum(r["coverage"]["fallback"] for r in ok),
                     "supplementary_start": sum(r["coverage"]["supplementary_start"] for r in ok),
                     "supplementary_end": sum(r["coverage"]["supplementary_end"] for r in ok),
                     "frames_by_source": count([f["source"] for f in frames]),
                     "frames_not_usable": sum(not f["usable"] for f in frames),
                     "events_batched": sum(len(r["batches"]) > 1 for r in ok),
                     "frames_without_observation": sum(len(r["frames"]) - len(r.get("frame_observations", [])) for r in ok)},
        "inference": {"requests": len(bs), "truncated": sum(b["hit_max_tokens"] for b in bs),
                      "json_invalid": sum(b["json"] == "invalid" for b in bs),
                      "median_generate_s": round(statistics.median(b["generate_s"] for b in bs), 1) if bs else None,
                      "total_generate_h": round(sum(b["generate_s"] for b in bs) / 3600, 2),
                      "median_output_tokens": statistics.median(b["output_tokens"] for b in bs) if bs else None,
                      "max_input_tokens": max((b["input_tokens"] for b in bs), default=None),
                      "max_peak_vram_gb": max((b["peak_vram_gb"] for b in bs), default=None)}}


FRAME_PROVENANCE = ("label", "frame_id", "source", "clip_frame", "clip_time_s", "surgery_frame", "surgery_time_s",
                    "usable", "image", "video", "anchor_problems")


def model_settings():
    """The settings that determine a response (everything except runtime / environment measurements)."""
    from .infer import MODELS, model_path
    spec = MODELS["qwen35"]
    return {"label": spec["label"], "repo": spec["repo"], "revision": model_path(spec)[1], "env": spec["env"],
            "runner": "qwen_descriptions.infer.Qwen35 (as in vlm_comparison v1)",
            "weights": f"INT8 (bitsandbytes LLM.int8) language model; BF16 compute; not quantized: {spec['skip']}",
            "attention": "sdpa", "generation": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS, "enable_thinking": False},
            "image_processing": "Qwen3.5 processor defaults (patch 16, merge 2)"}


def reusable(rec, source_model, sha, settings, frames):
    """A record from another run is reused only if it is ok and its prompt, model settings and input frames match."""
    prov = lambda fs: [{k: f.get(k) for k in FRAME_PROVENANCE} for f in fs]
    return (rec.get("status") == "ok" and rec.get("prompt_sha256") == sha
            and all((source_model or {}).get(k) == v for k, v in settings.items())
            and prov(rec.get("frames", [])) == prov(frames))


def run(selection, run_name, outputs="outputs", data="data", retry=False, reuse_from=None):
    """selection: {case: [clips] or None for every clip of the case}; reuse_from: run name to copy matching records from."""
    prompt = load_prompt(PROMPT_FILE)
    sha = hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest()
    model, model_meta = None, None
    settings = model_settings() if reuse_from else None
    for case, only in selection.items():
        spans, fps = case_events(case, outputs)
        adir = Path(outputs) / case / "anchor_frames" / "v1"
        anchors = json.load(open(adir / "anchors.json"))["anchors"]
        out = Path(outputs) / case / "qwen_descriptions" / run_name
        out.mkdir(parents=True, exist_ok=True)
        jl = out / "observations.jsonl"
        recs = load_records(jl)
        clips = [c for c in spans if only is None or c in only]
        todo = [c for c in clips if c not in recs or recs[c].get("prompt_sha256") != sha
                or (retry and recs[c]["status"] != "ok")]
        src = Path(outputs) / case / "qwen_descriptions" / str(reuse_from)
        src_recs = load_records(src / "observations.jsonl") if reuse_from else {}
        src_model = json.load(open(src / "manifest.json"))["model"] if src_recs else None
        print(f"{case}: {len(clips)} events, {len(todo)} to run", flush=True)
        for clip in todo:
            ev_anchors = [a for a in anchors if a["clip"] == clip]
            if clip in src_recs and reusable(src_recs[clip], src_model, sha, settings,
                                             event_inputs(case, clip, spans[clip], fps, ev_anchors, adir, data)[0]):
                r = {**src_recs[clip], "reused_from": f"{src}/observations.jsonl (prompt, model settings and input frames identical)"}
            else:
                if model is None:
                    model, model_meta = load_model()
                r = observe_event(model, case, clip, spans[clip], fps, ev_anchors, adir, prompt, sha, data)
            recs[clip] = r
            with open(jl, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            b = r.get("batches", [])
            print(f"{case}/{clip}: {r['status']}{' (reused)' if r.get('reused_from') else ''} frames={len(r.get('frames', []))} requests={len(b)} "
                  f"gen={sum(x['generate_s'] for x in b):.0f}s out={[x['output_tokens'] for x in b]} "
                  f"vram={max((x['peak_vram_gb'] for x in b), default='')}GB "
                  f"{(r.get('error') or '; '.join(e for x in b for e in x['errors']))[:300]}", flush=True)
        ordered = [recs[c] for c in spans if c in recs]
        with open(jl, "w") as fh:                   # compact: one line per event, timeline order
            fh.writelines(json.dumps(r) + "\n" for r in ordered)
        mpath = out / "manifest.json"
        meta = model_meta or (json.load(open(mpath))["model"] if mpath.exists() else src_model)
        json.dump(manifest(case, run_name, ordered, len(spans), meta, sha, adir, data, outputs), open(mpath, "w"), indent=1)


def load_model():
    import platform
    import torch
    import transformers
    import bitsandbytes
    from .infer import GPU_FRACTION, MODELS, Qwen35, model_path
    spec = MODELS["qwen35"]
    path, _ = model_path(spec)
    free, total = torch.cuda.mem_get_info()     # other processes (e.g. Windows apps) may hold GPU memory
    torch.cuda.set_per_process_memory_fraction(min(GPU_FRACTION, (free - 0.3 * 2**30) / total))
    t0 = time.time()
    model = Qwen35(path, spec)
    return model, {
        **model_settings(),
        "gpu_memory_cap_gb": round(min(GPU_FRACTION * total, free - 0.3 * 2**30) / 2**30, 2),
        "gpu_free_at_start_gb": round(free / 2**30, 2),
        "load_s": round(time.time() - t0, 1), "vram_after_load_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
        "torch": torch.__version__, "transformers": transformers.__version__, "bitsandbytes": bitsandbytes.__version__,
        "gpu": torch.cuda.get_device_name(0), "python": platform.python_version()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true", help="the six review clips, written to run 'pilot'")
    g.add_argument("--cases", nargs="+", choices=CASES, help="every event of these cases")
    g.add_argument("--clips", nargs="+", help="case/clip ids, e.g. case_b/clip_029")
    p.add_argument("--run", default=None, help="output run name (default: pilot or v1)")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--data", default="data")
    p.add_argument("--retry-failed", action="store_true", help="rerun cached events whose status is not ok")
    p.add_argument("--reuse-from", default=None, help="run name (e.g. pilot_v2) whose ok records are copied when the "
                   "prompt hash, model settings and input frames match")
    p.add_argument("--no-report", action="store_true")
    a = p.parse_args()
    if a.cases:
        sel = {c: None for c in a.cases}
    else:
        sel = {}
        for cid in PILOT if a.pilot else a.clips:
            case, clip = cid.split("/")
            sel.setdefault(case, []).append(clip)
    name = a.run or ("pilot" if a.pilot else "v1")
    run(sel, name, a.outputs, a.data, a.retry_failed, a.reuse_from)
    if not a.no_report:
        from .observe_report import write
        for case in sel:
            print(write(Path(a.outputs) / case / "qwen_descriptions" / name))


if __name__ == "__main__":
    main()
