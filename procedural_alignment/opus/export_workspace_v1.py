"""Evidence-only workspace for the Claude Opus procedural-alignment experiments (case_a prompt and evidence policy;
only the case facts in the README/TASK_PROMPT templates change). Only the dp:vjepa+dino grouping and its semantic
refinement are passed on (two experiments: original and V2 notes); the first case_a and case_b workspaces also had
the cpd:vjepa start (four experiments) and are kept in their evidence archives with the exporter version that made them.

    python3 procedural_alignment/opus/export_workspace_v1.py case_c                 # -> claude_procedural_alignment_case_c/
    python3 procedural_alignment/opus/export_workspace_v1.py case_a --dest <empty>  # explicit destination

Copies cached outputs only (no model). Excludes ground truth, evaluation, Qwen alignment predictions, layer-B and
rejected claims, the raw note, images and video. The case label is replaced by a pseudonym everywhere (also inside
npz string arrays) and the workspace is scanned for identifiers; any hit aborts.
"""
import argparse, csv, io, json, os, re, sys
from pathlib import Path

import numpy as np

# case id -> workspace pseudonym, from a private JSON file (never in the repository)
ALIAS = json.load(open(os.environ["AA_CASE_ALIASES"])) if os.environ.get("AA_CASE_ALIASES") else {}
REPO = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).resolve().parent / "templates_v1"
FILES = [  # (source under outputs/<case>/, evidence name)
    ("numerical_grouping/v1/microclip_index.json", "01_microclip_index.json"),
    ("numerical_grouping/v1/vjepa_similarity.npz", "02_vjepa_clip_similarity.npz"),
    ("numerical_grouping/v1/vjepa_edge_scores.csv", "02_vjepa_edge_scores.csv"),
    ("numerical_grouping/v1/dino_similarity.npz", "03_dino_clip_similarity.npz"),
    ("numerical_grouping/v1/dino_edge_scores.csv", "03_dino_edge_scores.csv"),
    ("numerical_grouping/v1/dino_gap_curve.json", "03_dino_gap_curve.json"),
    ("dino_embeddings/v1/similarities.npz", "03_dino_anchor_similarity_full_anatomy.npz"),
    ("dino_embeddings/v2/similarities.npz", "03_dino_anchor_similarity_local.npz"),
    ("dino_embeddings/v1/consecutive_similarity.csv", "03_dino_anchor_consecutive_full_anatomy.csv"),
    ("dino_embeddings/v2/consecutive_similarity.csv", "03_dino_anchor_consecutive_local.csv"),
    ("qwen_descriptions/v1/observations.jsonl", "04_05_clip_observations.jsonl"),
    ("numerical_grouping/v1/groupings.json", "06_numerical_groupings.json"),
    ("semantic_refinement/v1/refined_groupings.json", "07_semantic_refined_groupings.json"),
    ("semantic_refinement/v1/signatures.json", "07_semantic_signatures.json"),
    ("semantic_refinement/v1/comparisons.json", "07_semantic_comparisons.json"),
    ("note_steps/v1/steps_reviewed.json", "08_operative_steps_reviewed.json"),
    ("note_densification/v2/alignment_ready.json", "09_alignment_ready_v2.json"),
]
DP = "dp:vjepa+dino"  # the only numerical grouping passed on (the other 8 hypotheses are dropped)
# Their workspaces (already run) included the local DINO crop; later cases leave it out (not used in the pipeline).
LOCAL_DINO_CASES = {"case_a", "case_b"}
CROP_TEXT = {True: {"crops_index": "`full`, `anatomy` and `local`",
                    "crops_clip": "Three crops: `full`, `anatomy` (tools masked) and `local` (around the activity).",
                    "anchor_sim_files": "`03_dino_anchor_similarity_full_anatomy.npz`, `03_dino_anchor_similarity_local.npz`",
                    "anchor_sim_crops": "`full`, `anatomy` / `local`"},
             False: {"crops_index": "`full` and `anatomy`", "crops_clip": "Two crops: `full` and `anatomy` (tools masked).",
                     "anchor_sim_files": "`03_dino_anchor_similarity_full_anatomy.npz`", "anchor_sim_crops": "`full`, `anatomy`"}}
MONTH = r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sept?(ember)?|oct(ober)?|nov(ember)?|dec(ember)?)\.?[ _-]?\d{1,2}\b"


def steps_only(s):
    d = json.loads(s)
    return json.dumps({"case": d["case"], "steps": d["steps"], "global_uncertainties": d["global_uncertainties"]}, indent=1)


def is_local(k):
    return k == "local" or k.startswith("local_")


def drop_keys(o, drop):
    if isinstance(o, dict):
        return {k: drop_keys(v, drop) for k, v in o.items() if not drop(k)}
    return [drop_keys(v, drop) for v in o] if isinstance(o, list) else o


def strip_local(text, name):
    """Remove local-DINO keys (JSON) or columns (CSV) from a 01_/03_ evidence file."""
    if name.endswith(".json"):
        return json.dumps(drop_keys(json.loads(text), is_local), indent=1)
    rows = list(csv.reader(io.StringIO(text)))
    keep = [i for i, h in enumerate(rows[0]) if not is_local(h)]
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([[r[i] for i in keep] for r in rows])
    return out.getvalue()


def dp_only(text):
    """06 evidence restricted to the DP hypothesis (semantic_refinement v1 already refines only that start)."""
    d = json.loads(text)
    d.pop("edge_consensus")  # votes of all 9 hypotheses
    d["hypotheses"] = [h for h in d["hypotheses"] if h["id"] == DP]
    return json.dumps(d, indent=1)


def facts(src, alias):
    ix = json.load(open(src / "numerical_grouping/v1/microclip_index.json"))
    clips, off = ix["clips"], int(ix["source_offset_frames"])
    starts = {s["start"]: s for s in json.load(open(src / "semantic_refinement/v1/refined_groupings.json"))["starts"]}
    rounds = json.load(open(src / "semantic_refinement/v1/manifest.json"))["parameters"]["max_iter"]
    anchors = len(np.load(src / "dino_embeddings/v1/similarities.npz")["anchor_id"])
    steps = json.load(open(src / "note_steps/v1/steps_reviewed.json"))["steps"]
    dp = starts[DP]
    conv = "" if dp["converged"] else (f" The {dp['refined']['n_groups']}-group\n  refinement had not converged "
                                       f"after {rounds} rounds.")
    offset = ("- For this case processed seconds equal recording seconds (`source_offset_frames` = 0), so fields prefixed\n"
              "  `recording_` hold the same values.\n") if off == 0 else (
              f"- For this case processed seconds = recording seconds − {off / 30:.3f} s (`source_offset_frames` = {off});\n"
              "  fields prefixed `recording_` hold recording seconds.\n")
    return {"alias": alias, "n_clips": len(clips), "last_clip": clips[-1]["clip_id"], "t0": f"{clips[0]['start_s']:.3f}",
            "t1": f"{clips[-1]['end_s']:.1f}", "rec_offset": ix["recording_offset_frames"], "offset_sentence": offset,
            "n_anchors": anchors, "n_dp_start": dp["original"]["n_groups"], "n_dp": dp["refined"]["n_groups"], "n_steps": len(steps),
            "convergence": conv}


def render(name, f):
    text = (TEMPLATES / name).read_text()
    for k, v in f.items():
        text = text.replace(f"@@{k}@@", str(v))
    assert "@@" not in text, name
    return text


def check_prerequisites(src, files):
    missing = [s for s, _ in files if not (src / s).exists()]
    missing += [s for s in ("semantic_refinement/v1/manifest.json",) if not (src / s).exists()]
    if missing:
        sys.exit("missing prerequisites:\n  " + "\n  ".join(missing))
    st = json.load(open(src / "note_steps/v1/steps_reviewed.json"))
    assert st["status"] == "ok", "steps_reviewed.json status is not ok"
    ar = json.load(open(src / "note_densification/v2/alignment_ready.json"))
    assert "B" not in ar["layers"], "alignment_ready.json contains layer B"
    starts = {s["start"] for s in json.load(open(src / "semantic_refinement/v1/refined_groupings.json"))["starts"]}
    assert starts == {DP}, f"semantic_refinement v1 must refine only {DP}: {starts}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--dest")
    a = p.parse_args()
    case, alias = a.case, ALIAS[a.case]
    src = REPO / "outputs" / case
    dest = Path(a.dest) if a.dest else Path(f"claude_procedural_alignment_{alias}")
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"{dest} exists and is not empty; refusing to overwrite")
    local = case in LOCAL_DINO_CASES
    files = FILES if local else [(s, d) for s, d in FILES if "_local" not in d]
    check_prerequisites(src, files)
    ev = dest / "evidence"
    ev.mkdir(parents=True)
    (dest / "predictions").mkdir()
    for s, d in files:
        if s.endswith(".npz"):
            z = np.load(src / s)
            np.savez_compressed(ev / d, **{k: (np.char.replace(z[k], case, alias) if z[k].dtype.kind == "U" else z[k])
                                          for k in z.files if local or not is_local(k)})
        else:
            t = (src / s).read_text()
            if not local and d.startswith(("01_", "03_")):
                t = strip_local(t, d)
            if d.startswith("06_"):
                t = dp_only(t)
            (ev / d).write_text((steps_only(t) if d.startswith("08_") else t).replace(case, alias))
    f = {**facts(src, alias), **CROP_TEXT[local]}
    for name in ("README.md", "TASK_PROMPT.md"):
        (dest / name).write_text(render(name, f))
    # identifier scan: case label, dates, absolute paths (text files and npz string arrays)
    pat = re.compile(rf"{re.escape(case)}|{MONTH}|\b\d{{1,2}}(st|nd|rd|th)\b|/home/", re.I)
    hits = []
    for q in dest.rglob("*"):
        if q.suffix == ".npz":
            z = np.load(q)
            hits += [f"{q.name}:{k}" for k in z.files if z[k].dtype.kind == "U" and any(pat.search(str(x)) for x in z[k].ravel())]
        elif q.is_file():
            hits += [f"{q.name}: {m.group(0)!r}" for m in pat.finditer(q.read_text())]
    if hits:
        sys.exit("identifier scan failed (workspace left in place for inspection):\n  " + "\n  ".join(hits[:20]))
    print(json.dumps({k: v for k, v in f.items() if k not in ("offset_sentence", "convergence") and k not in CROP_TEXT[local]}), "->", dest)


if __name__ == "__main__":
    main()
