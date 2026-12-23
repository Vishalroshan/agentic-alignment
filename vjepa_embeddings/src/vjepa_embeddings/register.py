"""Register an existing complete legacy cache under outputs/ without copying or re-running.

    aa-vjepa-register --case case_b --cache LEGACY/trajectory/case_b \
        --masks-run LEGACY/masks_run/case_b --video data/case_b/raw/case_b.mp4 \
        --out-dir outputs/case_b/vjepa/v1

The output directory gets one symbolic link per cache entry (emb/, units.json, ...),
plus two real files: timeline.json (generic timeline, so downstream stages need no
masks run) and provenance.json (where the cache came from, its settings, and SHA-256
of every linked file, so later changes to the linked source can be detected).
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
from alignment_common.legacy_cache import verify_cache, load_full_scene
from alignment_common.timeline import make_timeline, timeline_from_masks_run, TIMELINE_FILE
from alignment_common.provenance import git_revision


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def register(case, cache, out_dir, masks_run=None, video=None, source_offset_frames=0, note=None):
    cache, out = Path(cache).resolve(), Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    meta = json.loads((cache/"meta.json").read_text()) if (cache/"meta.json").exists() else {}
    if meta.get("limit") or meta.get("status", "complete") != "complete":
        raise ValueError("Refusing an incomplete or --limit cache")
    check = verify_cache(cache)
    units = json.loads((cache/"units.json").read_text())
    lens = [(c, n) for u in units for c, n in zip(u["clips"], u["lengths"])]
    if masks_run and [(s["name"], s["n_frames"]) for s in
                      timeline_from_masks_run(masks_run)["sources"]] != lens:
        raise ValueError("Cache units disagree with the masks run anchors")
    sources = [{"name": c, "n_frames": n} for c, n in lens]
    if video:
        import cv2
        cap = cv2.VideoCapture(str(video))
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if len(sources) != 1 or n_video != sources[0]["n_frames"]:
            raise ValueError(f"Video frame count {n_video} does not match the cache timeline")
        sources[0]["path"] = str(Path(video).resolve())
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for entry in sorted(cache.iterdir()):
        os.symlink(entry, out/entry.name)
        for f in ([entry] if entry.is_file() else sorted(entry.rglob("*"))):
            if f.is_file():
                files[str(f.relative_to(cache))] = {"sha256": sha256(f), "bytes": f.stat().st_size,
                                                    "mtime": datetime.datetime.fromtimestamp(
                                                        f.stat().st_mtime).isoformat()}
    t, _ = load_full_scene(cache)
    tl = make_timeline(sources, source_offset_frames,
                       provenance={"legacy_cache": str(cache),
                                   "masks_run": str(Path(masks_run).resolve()) if masks_run else None})
    (out/TIMELINE_FILE).write_text(json.dumps(tl, indent=1) + "\n")
    prov = {"case": case, "kind": "registered legacy V-JEPA cache (symbolic links, not re-run)",
            "legacy_cache": str(cache), "legacy_masks_run": str(Path(masks_run).resolve()) if masks_run else None,
            "legacy_meta": meta, "verify_cache": check, "n_valid_rows": int(len(t)),
            "linked_files": files, "registered_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "registered_by_code_revision": git_revision(Path(__file__).parent),
            "legacy_code_revision": git_revision(cache), "note": note}
    (out/"provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return prov


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True)
    p.add_argument("--cache", required=True, help="complete legacy cache directory")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--masks-run", help="legacy masks run the cache was made from (cross-check)")
    p.add_argument("--video", help="processed video the cache covers (frame-count check)")
    p.add_argument("--source-offset-frames", type=int, default=0)
    p.add_argument("--note")
    a = p.parse_args()
    prov = register(a.case, a.cache, a.out_dir, a.masks_run, a.video, a.source_offset_frames, a.note)
    print(json.dumps({k: prov[k] for k in ("case", "legacy_cache", "verify_cache", "n_valid_rows")}))


if __name__ == "__main__":
    main()
