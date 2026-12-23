"""Chronologically ordered surgical steps from operative-note PDFs with Qwen3.5-9B (text only).

    aa-note-steps --cases case_e case_b case_a   # -> outputs/<case>/note_steps/v1/{note.txt, steps.json, manifest.json}
    aa-note-steps --cases case_a --run v2 --prompt extract_v2

Run in the vlm_qwen35 environment. The PDF text is extracted with PyMuPDF (page texts joined by a
newline) and saved unchanged as note.txt. One request per note with the extract_v1 prompt; the model,
checkpoint, quantization and runner are qwen_descriptions' (observe.load_model). A note whose text
duplicates an earlier case's is flagged and not processed. Completed notes are cached in steps.json
and skipped when the prompt, model settings and note text are unchanged. Never read: ground truth,
video, visual observations, candidate boundaries.
"""
import argparse
import difflib
import glob
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

from qwen_descriptions.report import parse

PROMPT_VERSION = "extract_v1"
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / f"{PROMPT_VERSION}.md"
PLACEHOLDER = "{{OPERATIVE_NOTE_TEXT}}"
MAX_NEW_TOKENS = 8192
DUPLICATE_SIMILARITY = 0.9      # normalized-text similarity at or above which a note is flagged as a duplicate
TOP_KEYS = ("steps", "excluded_preparation", "global_uncertainties")
STEP_KEYS = ("step_id", "step_name", "anatomical_target", "description", "actions", "instruments", "spatial_details",
             "expected_anatomical_change", "endoscope_angle_degrees", "video_observability", "source_text",
             "uncertainties")
LIST_KEYS = ("actions", "instruments", "spatial_details", "endoscope_angle_degrees", "source_text", "uncertainties")
OBSERVABILITY = ("likely", "uncertain", "unlikely")


def sha256(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def normalize(text):
    return " ".join(text.split())


def available_notes(data="data"):
    """{case: pdf path} for every case with exactly one PDF in data/<case>/operative_note/, in case order."""
    notes = {}
    for d in sorted(glob.glob(os.path.join(data, "*", "operative_note"))):
        pdfs = sorted(glob.glob(os.path.join(d, "*.pdf")))
        if len(pdfs) == 1:
            notes[Path(d).parent.name] = pdfs[0]
    return notes


def extract_text(pdf):
    import pymupdf
    with pymupdf.open(pdf) as doc:
        text = "\n".join(page.get_text() for page in doc)
        return text, {"pdf": pdf, "pdf_sha256": sha256(Path(pdf).read_bytes()), "pages": doc.page_count,
                      "library": f"PyMuPDF {pymupdf.__version__} (page.get_text(), pages joined by a newline)"}


def duplicates(texts, threshold=DUPLICATE_SIMILARITY):
    """{case: {"case": most similar earlier case, "similarity": s, "duplicate": bool}} in the order of texts."""
    out, norm = {}, {c: normalize(t).lower() for c, t in texts.items()}
    for i, c in enumerate(texts):
        earlier = list(texts)[:i]
        if not earlier:
            out[c] = {"case": None, "similarity": None, "duplicate": False}
            continue
        sims = {e: 1.0 if norm[e] == norm[c] else difflib.SequenceMatcher(None, norm[e], norm[c], autojunk=False).ratio()
                for e in earlier}
        best = max(sims, key=sims.get)
        out[c] = {"case": best, "similarity": round(sims[best], 3), "duplicate": sims[best] >= threshold}
    return out


def build_prompt(template, note):
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"{PROMPT_FILE} must contain {PLACEHOLDER} exactly once")
    return template.replace(PLACEHOLDER, note)


def locate(passage, note):
    """'exact' | 'ignoring_case' | 'fragments' (every part around an ellipsis found) | 'missing', after
    whitespace normalization."""
    p, n = normalize(passage), normalize(note)
    if p and p in n:
        return "exact"
    if p and p.lower() in n.lower():
        return "ignoring_case"
    parts = [normalize(x) for x in p.replace("…", "...").split("...") if normalize(x)]
    if len(parts) > 1 and all(x.lower() in n.lower() for x in parts):
        return "fragments"
    return "missing"


def validate(obj, note):
    """(errors, warnings, source passages with their location in the note) of one parsed response."""
    if obj is None:
        return ["response is not valid JSON"], [], []
    errors, warnings, passages = [], [], []
    if [k for k in TOP_KEYS if k not in obj]:
        errors.append(f"missing top-level keys {[k for k in TOP_KEYS if k not in obj]}")
    steps = obj.get("steps")
    if not isinstance(steps, list) or not steps:
        return errors + ["'steps' is not a non-empty list"], warnings, passages
    ids = [s.get("step_id") if isinstance(s, dict) else None for s in steps]
    if ids != list(range(1, len(steps) + 1)):
        errors.append(f"step_id not consecutive from 1: {ids}")
    for s in steps:
        if not isinstance(s, dict):
            errors.append(f"step is not an object: {s!r}"[:200])
            continue
        sid = s.get("step_id")
        if [k for k in STEP_KEYS if k not in s]:
            errors.append(f"step {sid}: missing {[k for k in STEP_KEYS if k not in s]}")
        warnings += [f"step {sid}: '{k}' is not a list" for k in LIST_KEYS if k in s and not isinstance(s[k], list)]
        src = s.get("source_text") if isinstance(s.get("source_text"), list) else []
        if not [p for p in src if isinstance(p, str) and p.strip()]:
            errors.append(f"step {sid}: no source_text passage")
        for p in src:
            if isinstance(p, str) and p.strip():
                where = locate(p, note)
                passages.append({"step_id": sid, "passage": p, "found": where})
                if where == "missing":
                    errors.append(f"step {sid}: source passage not in the note: {p[:120]!r}")
                elif where != "exact":
                    warnings.append(f"step {sid}: source passage found only {where.replace('_', ' ')}: {p[:80]!r}")
        if s.get("video_observability") not in OBSERVABILITY:
            warnings.append(f"step {sid}: video_observability {s.get('video_observability')!r} not in {list(OBSERVABILITY)}")
        angles = s.get("endoscope_angle_degrees")
        if isinstance(angles, list) and not all(isinstance(a, (int, float)) for a in angles):
            warnings.append(f"step {sid}: endoscope_angle_degrees not all numbers: {angles}")
    return errors, warnings, passages


def cached(path, prompt_sha, settings, note_sha):
    if not path.exists():
        return None
    r = json.load(open(path))
    same = (r.get("prompt_sha256") == prompt_sha and r.get("note_sha256") == note_sha
            and all(r.get("model", {}).get(k) == v for k, v in settings.items()))
    return r if same else None


def review(case, r):
    print(f"\n=== {case}: {r['status']} · {len(r.get('steps') or [])} steps · output {r.get('inference', {}).get('output_tokens')} "
          f"tokens · {r.get('inference', {}).get('generate_s')} s")
    for s in r.get("steps") or []:
        if isinstance(s, dict):
            print(f"{s.get('step_id'):>3}. {s.get('step_name')}  [{s.get('video_observability')}]\n"
                  f"     target: {s.get('anatomical_target')}\n     actions: {s.get('actions')}")
    for k in ("errors", "warnings"):
        for m in r.get("validation", {}).get(k, []):
            print(f"  {k[:-1]}: {m}")


def run(cases, outputs="outputs", data="data", run_name="v1", retry=False):
    from qwen_descriptions.observe import load_model, model_settings
    template = PROMPT_FILE.read_text()
    prompt_sha = sha256(template)
    settings = model_settings()
    settings["generation"] = {**settings["generation"], "max_new_tokens": MAX_NEW_TOKENS}
    notes = available_notes(data)
    missing = [c for c in cases if c not in notes]
    if missing:
        raise SystemExit(f"no single operative-note PDF for {missing} in {data}/<case>/operative_note/")
    texts, sources = {}, {}
    for c in notes:
        texts[c], sources[c] = extract_text(notes[c])
    dup = duplicates(texts)
    model, meta = None, None
    for case in cases:
        out = Path(outputs) / case / "note_steps" / run_name
        out.mkdir(parents=True, exist_ok=True)
        note, note_sha = texts[case], sha256(texts[case])
        (out / "note.txt").write_text(note)
        status, r = None, None
        if dup[case]["duplicate"]:
            status = "duplicate"
            print(f"{case}: note duplicates {dup[case]['case']} (similarity {dup[case]['similarity']}); not processed")
        else:
            r = cached(out / "steps.json", prompt_sha, settings, note_sha)
            if r and (r["status"] == "ok" or not retry):
                print(f"{case}: cached ({r['status']})")
            else:
                if model is None:
                    model, meta = load_model()
                    meta["generation"] = settings["generation"]
                r = extract_case(model, case, build_prompt(template, note), note, note_sha, prompt_sha, meta)
                json.dump(r, open(out / "steps.json", "w"), indent=1)
            status = r["status"]
            review(case, r)
        json.dump({"schema_version": 1, "case": case, "run": run_name, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "status": status, "source": sources[case],
                   "note": {"file": "note.txt", "chars": len(note), "sha256": note_sha},
                   "duplicate_check": {"threshold": DUPLICATE_SIMILARITY, "compared_with": "earlier cases in case order",
                                       "most_similar": dup[case]["case"], "similarity": dup[case]["similarity"],
                                       "duplicate_of": dup[case]["case"] if dup[case]["duplicate"] else None},
                   "prompt": {"version": PROMPT_VERSION, "file": os.path.relpath(PROMPT_FILE), "sha256": prompt_sha},
                   "model": (r or {}).get("model") or settings,
                   "outputs": {"steps": None if status == "duplicate" else "steps.json"},
                   "not_read": ["ground-truth annotations", "video", "visual observations", "candidate boundaries"]},
                  open(out / "manifest.json", "w"), indent=1)


def extract_case(model, case, prompt, note, note_sha, prompt_sha, meta):
    import torch
    r = {"case": case, "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha, "note_sha256": note_sha,
         "model": meta}
    try:
        torch.cuda.reset_peak_memory_stats()
        text, gen_s, n_in, n_out, _ = model([("text", prompt)], max_new_tokens=MAX_NEW_TOKENS)
        obj, how = parse(text)
        errors, warnings, passages = validate(obj, note)
        if n_out >= MAX_NEW_TOKENS:
            errors.insert(0, f"hit max_new_tokens={MAX_NEW_TOKENS} (truncated)")
        r.update(status="ok" if not errors else "invalid", **{k: (obj or {}).get(k) for k in TOP_KEYS},
                 validation={"json": how, "errors": errors, "warnings": warnings, "source_passages": passages},
                 raw_response=text,
                 inference={"generate_s": round(gen_s, 2), "input_tokens": n_in, "output_tokens": n_out,
                            "hit_max_tokens": n_out >= MAX_NEW_TOKENS,
                            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    except Exception as e:                          # recorded, never hidden
        r.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    return r


def main():
    global PROMPT_VERSION, PROMPT_FILE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--data", default="data")
    p.add_argument("--run", default="v1")
    p.add_argument("--prompt", default=PROMPT_VERSION, help="prompt version in prompts/ (extract_v2 adds infiltration and packing steps)")
    p.add_argument("--retry-failed", action="store_true", help="rerun cached notes whose status is not ok")
    a = p.parse_args()
    PROMPT_VERSION, PROMPT_FILE = a.prompt, PROMPT_FILE.with_name(f"{a.prompt}.md")
    run(a.cases, a.outputs, a.data, a.run, a.retry_failed)


if __name__ == "__main__":
    main()
