"""Opus v2 workspace: only the evidence texts that Qwen's procedural alignment v2 received, rendered by Qwen's own code.

    conda run -n vlm_qwen35 python procedural_alignment/opus/export_workspace_v2.py case_a   # -> claude_procedural_alignment_case_a_v2/

Needs the frozen Qwen run outputs/<case>/procedural_alignment/v2 (start dp:vjepa+dino, note variant original,
note_steps v2 steps). No model is run. Evidence: the step texts (procedural_alignment.notes.load_original),
and for each starting group its semantic signature (sig_text), clip evidence (render_group) and the change lines
between its clips (as in the split prompt); for each adjacent pair the junction evidence (render_junction) and
change percentiles (numeric_text). Not passed on: images, video, embeddings, similarity or edge-score files, raw
observations, note text, densified notes, Qwen's alignment outputs, ground truth. Every compat, merge and split
prompt of the Qwen run is rebuilt from the exported texts and must hash to the request Qwen made.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

from procedural_alignment.notes import load_original
from procedural_alignment.run import edge_lines, template
from semantic_refinement.evidence import edge_numerics, load, render_group, render_junction
from semantic_refinement.run import gkey, numeric_text, sig_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_workspace_v1 import ALIAS, MONTH  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).resolve().parent / "templates_v2"
DP, RUN, NOTES_RUN = "dp:vjepa+dino", "v2", "v2"


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("--dest")
    a = p.parse_args()
    case, alias = a.case, ALIAS[a.case]
    out = REPO / "outputs"
    o, qa = out / case, out / case / "procedural_alignment" / RUN
    dest = Path(a.dest) if a.dest else Path(f"claude_procedural_alignment_{alias}_v2")
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"{dest} exists and is not empty; refusing to overwrite")
    man = json.load(open(qa / "manifest.json"))
    if not man.get("frozen_predictions"):
        sys.exit(f"Qwen {RUN} alignment is not frozen ({qa})")
    steps_file = o / "note_steps" / NOTES_RUN / "steps_reviewed.json"
    sg_dir = o / "semantic_refinement" / "v1"
    for f in (steps_file, sg_dir / "refined_groupings.json", sg_dir / "signatures.json"):
        assert sha(f.read_bytes()) in man["inputs"].values(), f"{f} differs from the input of the Qwen run"

    ctx = load(case, str(out))
    steps = load_original(str(out), case, NOTES_RUN)
    steps_text = "\n\n".join(steps[i]["text"] for i in sorted(steps))
    groups = [g["clips"] for g in {s["start"]: s for s in json.load(open(sg_dir / "refined_groupings.json"))["starts"]}[DP]
              ["refined"]["groups"]]
    sigs = {s["key"]: s for s in json.load(open(sg_dir / "signatures.json"))["signatures"]}
    gid = {gkey(g): f"G{i:02d}" for i, g in enumerate(groups, 1)}
    clips = ctx["clips"]

    def span(g):
        x, y = clips[ctx["pos"][g[0]]], clips[ctx["pos"][g[-1]]]
        return {"start_s": x["start_s"], "end_s": y["end_s"], "recording_start_s": x["rec_start_s"],
                "recording_end_s": y["rec_end_s"], "duration_s": y["end_s"] - x["start_s"]}

    # texts exactly as Qwen's prompts receive them
    T = {"sig": {}, "ev": {}, "edges": {}, "junction": {}, "numeric": {}}
    gtxt, jtxt, gjson = [], [], []
    for g in groups:
        k = gkey(g)
        T["sig"][k] = sig_text(sigs[k])
        T["ev"][k], _, level = render_group(ctx, g)
        T["edges"][k] = "\n".join(edge_lines(ctx, g))
        s = span(g)
        gjson.append({"group": gid[k], "key": k, "clips": g, **s})
        gtxt += [f"## {gid[k]}  {k}  ({len(g)} clips, {s['duration_s']:.1f} s; recording {s['recording_start_s']:.1f}"
                 f"-{s['recording_end_s']:.1f} s; evidence compaction level {level})",
                 "### Signature", T["sig"][k], "### Clip evidence", T["ev"][k],
                 "### Change between consecutive clips", T["edges"][k] or "(single clip)", ""]
    for a_, b_ in zip(groups, groups[1:]):
        k = f"{gkey(a_)}|{gkey(b_)}"
        T["junction"][k] = render_junction(ctx, a_, b_)[0]
        T["numeric"][k] = numeric_text(edge_numerics(ctx, a_, b_))
        e = ctx["pos"][a_[-1]]
        jtxt += [f"## {gid[gkey(a_)]} | {gid[gkey(b_)]}  (edge {e}; recording time {clips[e + 1]['rec_start_s']:.1f} s)",
                 T["numeric"][k], T["junction"][k], ""]

    # parity: rebuild every Qwen prompt of this run from the texts above
    tpl = {n: template(n) for n in ("compat_v1", "merge_v1", "split_v1")}
    compat = json.load(open(qa / "compatibility.json"))["variants"]["original"]
    for g in groups:
        k = gkey(g)
        want = compat[k]["request"]
        if want is None:
            assert not sigs[k].get("record")
            continue
        got = (tpl["compat_v1"].replace("{{SIGNATURE}}", T["sig"][k]).replace("{{DURATION}}", f"{sigs[k]['duration_s']:.1f}")
               .replace("{{STEPS}}", steps_text))
        assert sha(got) == want, f"compat prompt of {k} differs from Qwen's"
    ref = [c for c in json.load(open(qa / "refinements.json"))["configs"]]
    assert len(ref) == 1, "expected one configuration"
    for m in ref[0]["merge_review"]:
        x, y = m["pair"].split("|")
        got = (tpl["merge_v1"].replace("{{STEP}}", steps[m["step"]]["text"]).replace("{{SIG_A}}", T["sig"][x])
               .replace("{{SIG_B}}", T["sig"][y]).replace("{{JUNCTION}}", T["junction"][m["pair"]])
               .replace("{{NUMERIC}}", T["numeric"][m["pair"]]))
        assert sha(got) == m["request"], f"merge prompt of {m['pair']} differs from Qwen's"
    for s in ref[0]["split_review"]:
        k = s["group"]
        g = next(g for g in groups if gkey(g) == k)
        got = (tpl["split_v1"].replace("{{STEPS}}", "\n\n".join(steps[i]["text"] for i in s["steps"]))
               .replace("{{N_CLIPS}}", str(len(g))).replace("{{DURATION}}", f"{span(g)['duration_s']:.1f}")
               .replace("{{EVIDENCE}}", T["ev"][k]).replace("{{EDGES}}", T["edges"][k]))
        assert sha(got) == s["request"], f"split prompt of {k} differs from Qwen's"

    ev = dest / "evidence"
    ev.mkdir(parents=True)
    (dest / "predictions").mkdir()
    (ev / "steps.txt").write_text(steps_text + "\n")
    (ev / "groups.txt").write_text("\n".join(gtxt))
    (ev / "junctions.txt").write_text("\n".join(jtxt))
    (ev / "groups.json").write_text(json.dumps(gjson, indent=1))
    (ev / "clips.json").write_text(json.dumps([{"clip_id": c["clip_id"], "start_s": c["start_s"], "end_s": c["end_s"],
                                                "recording_start_s": c["rec_start_s"], "recording_end_s": c["rec_end_s"]}
                                               for c in clips], indent=1))
    f = {"alias": alias, "n_groups": len(groups), "n_clips": len(clips), "n_steps": len(steps),
         "n_junctions": len(groups) - 1}
    for name in ("README.md", "TASK_PROMPT.md"):
        t = (TEMPLATES / name).read_text()
        for k, v in f.items():
            t = t.replace(f"@@{k}@@", str(v))
        assert "@@" not in t, f"unfilled placeholder in {name}"
        (dest / name).write_text(t)
    pat = re.compile(rf"{re.escape(case)}|{MONTH}|\b\d{{1,2}}(st|nd|rd|th)\b|/home/", re.I)
    hits = [f"{q.name}: {m.group(0)!r}" for q in dest.rglob("*") if q.is_file() for m in pat.finditer(q.read_text())]
    if hits:
        sys.exit("identifier scan failed (workspace left in place for inspection):\n  " + "\n  ".join(hits[:20]))
    print(json.dumps({**f, "parity_checked": {"compat": len(groups), "merge": len(ref[0]["merge_review"]),
                                              "split": len(ref[0]["split_review"])}}), "->", dest)


if __name__ == "__main__":
    main()
