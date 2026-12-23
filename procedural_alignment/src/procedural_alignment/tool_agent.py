"""V3 agent: Qwen3.5-9B performs the original Claude Opus V2 task through tools over the unchanged evidence workspace.

    python -m procedural_alignment.tool_agent --workspace ../claude_procedural_alignment_case_a_v2 --case case_a \
        --run v3_agent_smoke --max-turns 25

The run directory gets a read-only copy of TASK_PROMPT.md, README.md and evidence/ (never predictions/). The first user
message is TASK_PROMPT.md verbatim; the system message holds a short note on the tools, README.md and steps.txt
verbatim, and a view of the persistent working document. Qwen decides what to read, record, revise and when to save.
Code validates (citation labels exist, ids exist, the fixed configuration is 13 contiguous runs in note order over the
flexible configuration's groups) and fills metadata (keys, clips, times, boundaries, unmatched lists, hashes); it makes
no alignment decision. When the active prompt exceeds the budget the oldest whole turns (assistant message, its tool
calls and their results) are evicted; the working document is never evicted. Partial results are written at any stop.
"""
import argparse
import hashlib
import json
import re
import shutil
import stat
import time
from pathlib import Path

from alignment_common.timeline import write_json

from . import staged_rules as R

BUDGET = 13000            # active prompt tokens (verified max 15,825 with headroom for MAX_NEW)
MAX_NEW = 1000
PAGE_TOKENS = 3000        # largest tool result
CONFIG_IDS = {"flexible": "dp:vjepa+dino+original_v2", "fixed": "dp:vjepa+dino+original_v2+fixed"}
LABEL = re.compile(r"\b(G\d\d(?:\s*\|\s*G\d\d)?):([abc]\d+)(?:\.(F\d+))?")
SYSTEM_NOTE = """You work in a text-only workspace through the tools listed above. The workspace holds TASK_PROMPT.md, README.md and evidence/ only. Scripts and subagents are not available: use the tools to read evidence.
Writing the task's output files is done by save_predictions: record your work with record_assessment, set_alignment and record_revision, then call save_predictions with the report and method texts when your predictions are final. Code fills in keys, clip lists, times, boundaries, unmatched lists and hashes from your decisions; it never decides for you.
Your context window is limited. When it fills, your oldest turns are removed. Everything you record (assessments, alignments, revisions, notes) stays in the WORKING DOCUMENT below and can be viewed with view_working; evidence can be read again at any time. Use note to keep reasoning you will need later.
Starting groups are G01-G23. Groups changed by accepted revisions are named as the working document shows (merged: G14+G15; split: G19a, G19b). config "flexible" = dp:vjepa+dino+original_v2; config "fixed" = dp:vjepa+dino+original_v2+fixed.
README.md and evidence/steps.txt follow verbatim."""


def tool(name, desc, props=None, req=()):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props or {}, "required": list(req)}}}


S, I, A = {"type": "string"}, {"type": "integer"}, {"type": "array", "items": {"type": "string"}}
TOOLS = [
    tool("list_files", "List the workspace files with their line and token counts."),
    tool("read_lines", "Read lines of a workspace file verbatim (1-based). Long results stop early and say where to continue.",
         {"file": S, "start": I, "count": I}, ("file", "start", "count")),
    tool("get_evidence", "Original evidence text by id: a group ('G05': signature, clip evidence and changes), a clip "
         "('G05:c3') or a junction ('G05|G06'). Long blocks come in pages split between clips.",
         {"id": S, "page": I}, ("id",)),
    tool("view_working", "Show the working document: 'overview', a group id (its assessments and assignments), "
         "'flexible', 'fixed', 'revisions' or 'notes'.", {"section": S}, ("section",)),
    tool("record_assessment", "Record (or revise) the compatibility of one group with one step. Cite evidence by "
         "label as printed, e.g. G05:c3.F2 or G05|G06:b1.F1, inside the support/contradict items.",
         {"group": S, "step": I, "compatibility": {"type": "string", "enum": ["compatible", "partial", "unclear", "incompatible"]},
          "support": A, "contradict": A, "missing": A, "alternatives": {"type": "array", "items": I}, "uncertainty": S},
         ("group", "step", "compatibility", "support", "contradict", "missing", "alternatives", "uncertainty")),
    tool("set_alignment", "Set (or revise) step assignments for some or all groups of one configuration and phase. "
         "Each assignment: {group, step (integer or null for unmatched), alternatives, ambiguous, rationale}. 'initial' "
         "uses the starting groups; 'final' uses the groups after accepted revisions.",
         {"config": {"type": "string", "enum": ["flexible", "fixed"]}, "phase": {"type": "string", "enum": ["initial", "final"]},
          "assignments": {"type": "array", "items": {"type": "object"}}}, ("config", "phase", "assignments")),
    tool("record_revision", "Record a merge or split review of the flexible configuration, accepted or rejected, with "
         "evidence labels. at: 'G05|G06' to merge two neighbouring groups; 'G19:c7' to split G19 after its clip c7.",
         {"kind": {"type": "string", "enum": ["merge", "split"]}, "at": S,
          "decision": {"type": "string", "enum": ["accepted", "rejected"]}, "evidence": A, "reason": S},
         ("kind", "at", "decision", "evidence", "reason")),
    tool("note", "Add a working note that is kept when old turns leave your context.", {"text": S}, ("text",)),
    tool("save_predictions", "Write the final predictions from the working document. Fails with a list of what is "
         "missing or invalid; then nothing is written.", {"report": S, "method": S}, ("report", "method")),
]
TYPES = {t["function"]["name"]: {k: v.get("type") for k, v in t["function"]["parameters"]["properties"].items()} for t in TOOLS}


# ---------------------------------------------------------------- evidence workspace (read-only, indexed)
class Workspace:
    def __init__(self, root, ntok):
        self.root, self.ntok = Path(root).resolve(), ntok
        ev = self.root / "evidence"
        self.groups = json.load(open(ev / "groups.json"))
        self.clips = json.load(open(ev / "clips.json"))
        self.pos = {c["clip_id"]: i for i, c in enumerate(self.clips)}
        self.blocks, self.labels = {}, set()
        for gid, body in self._split((ev / "groups.txt").read_text(), r"(?m)^## (G\d\d)  "):
            self._index(gid, body, r"(?m)^(?=Clip c\d+ )", r"(?m)^(?=### Change between)")
        for jid, body in self._split((ev / "junctions.txt").read_text(), r"(?m)^## (G\d\d \| G\d\d)"):
            self._index(jid.replace(" ", ""), body, r"(?m)^(?=Clip [ab]\d+ )", None)
        self.total_tokens = sum(u["tokens"] for b in self.blocks.values() for u in b if u["kind"] != "clip_alias")

    @staticmethod
    def _split(text, rx):
        heads = list(re.finditer(rx, text))
        return [(m.group(1), text[m.start():(heads[i + 1].start() if i + 1 < len(heads) else len(text))])
                for i, m in enumerate(heads)]

    def _index(self, bid, body, clip_rx, post_rx):
        post = ""
        if post_rx and re.search(post_rx, body):
            k = re.search(post_rx, body).start()
            body, post = body[:k], body[k:]
        parts = re.split(clip_rx, body)
        units = [{"kind": "head", "text": parts[0]}]
        for c in parts[1:]:
            cid = c.split()[1]
            units.append({"kind": "clip", "id": cid, "text": c})
            self.blocks[f"{bid}:{cid}"] = [{"kind": "clip_alias", "text": c, "tokens": self.ntok(c)}]
            self.labels.add(f"{bid}:{cid}")
            self.labels |= {f"{bid}:{m}" for m in re.findall(rf"(?m)^\s+({cid}\.F\d+)\b", c)}
        if post:
            units.append({"kind": "post", "text": post})
        for u in units:
            u["tokens"] = self.ntok(u["text"])
        self.blocks[bid] = units

    def pages(self, bid):
        out, cur, n = [], [], 0
        for u in self.blocks[bid]:
            if cur and n + u["tokens"] > PAGE_TOKENS:
                out.append(cur)
                cur, n = [], 0
            cur.append(u)
            n += u["tokens"]
        return out + ([cur] if cur else [])

    def path(self, f):
        p = (self.root / str(f)).resolve()
        if self.root not in p.parents or not p.is_file():
            raise ValueError(f"no such workspace file: {f}")
        return p

    def list_files(self):
        fs = sorted(p for p in self.root.rglob("*") if p.is_file())
        return "\n".join(f"{p.relative_to(self.root)}: {len(p.read_text().splitlines())} lines, "
                         f"{self.ntok(p.read_text())} tokens" for p in fs)

    def read_lines(self, f, start, count):
        lines = self.path(f).read_text().splitlines()
        start = max(1, int(start))
        out, n = [], 0
        for i in range(start - 1, min(len(lines), start - 1 + max(1, int(count)))):
            t = f"{i + 1}: {lines[i]}"
            n += self.ntok(t)
            if out and n > PAGE_TOKENS:
                out.append(f"[stopped at the size limit; continue with start={i + 1}]")
                break
            out.append(t)
        return f"[{f} lines {start}-{start + len(out) - 1} of {len(lines)}]\n" + "\n".join(out)

    def get_evidence(self, bid, page=1):
        bid = re.sub(r"\s+", "", str(bid))
        if bid not in self.blocks:
            raise ValueError(f"unknown evidence id {bid!r}; use G01-G23, G05:c3 or G05|G06")
        pg = self.pages(bid)
        k = int(page or 1)
        if not 1 <= k <= len(pg):
            raise ValueError(f"{bid} has {len(pg)} page(s)")
        return f"[{bid} page {k}/{len(pg)}]\n" + "".join(u["text"] for u in pg[k - 1]), [u for u in pg[k - 1]]

    def check_labels(self, items):
        """Labels cited in free-text items: (valid, invalid, items without any label)."""
        valid, invalid, bare = [], [], 0
        for it in items or []:
            found = [g.replace(" ", "") + f":{c}" + (f".{f}" if f else "") for g, c, f in LABEL.findall(str(it))]
            bare += not found
            for lab in found:
                (valid if lab in self.labels else invalid).append(lab)
        return valid, invalid, bare


# ---------------------------------------------------------------- persistent working document
class Working:
    def __init__(self, path, ws, steps):
        self.path, self.ws, self.K = Path(path), ws, steps
        self.s = json.load(open(self.path)) if self.path.exists() else {
            "assessments": {}, "history": [], "alignments": {c: {"initial": {}, "final": {}} for c in CONFIG_IDS},
            "revisions": {}, "notes": [], "viewed": {}, "evicted_turns": 0}

    def save(self):
        write_json(self.s, self.path)

    # groups of each phase (initial: G01-G23; final: after accepted flexible revisions)
    def initial_groups(self):
        return {g["group"]: g["clips"] for g in self.ws.groups}

    def edge_of(self, kind, at):
        G = self.initial_groups()
        if kind == "merge":
            m = re.fullmatch(r"(G\d\d)\|(G\d\d)", re.sub(r"\s+", "", at))
            if not m or m.group(1) not in G or m.group(2) not in G or int(m.group(2)[1:]) != int(m.group(1)[1:]) + 1:
                raise ValueError("merge 'at' must name two neighbouring starting groups, e.g. G05|G06")
            return self.ws.pos[G[m.group(1)][-1]], [m.group(1), m.group(2)]
        m = re.fullmatch(r"(G\d\d):c(\d+)", re.sub(r"\s+", "", at))
        if not m or m.group(1) not in G or not 1 <= int(m.group(2)) < len(G[m.group(1)]):
            raise ValueError("split 'at' must be a starting group and one of its clips except the last, e.g. G19:c7")
        return self.ws.pos[G[m.group(1)][int(m.group(2)) - 1]], [m.group(1)]

    def final_groups(self):
        G = self.initial_groups()
        bounds = {self.ws.pos[c[-1]] for c in list(G.values())[:-1]}
        acc = [r for r in self.s["revisions"].values() if r["decision"] == "accepted"]
        bounds = (bounds - {r["edge"] for r in acc if r["kind"] == "merge"}) | {r["edge"] for r in acc if r["kind"] == "split"}
        clips = [{"clip_id": c["clip_id"], "pos": i} for i, c in enumerate(self.ws.clips)]
        group_of = {c: g for g, cs in G.items() for c in cs}
        segs = R.segments_from(clips, bounds)
        split = {r["groups_before"][0]: True for r in acc if r["kind"] == "split"}
        return dict(zip(R.name_segments(segs, group_of, split), [[c["clip_id"] for c in s] for s in segs]))

    def groups_of(self, phase):
        return self.initial_groups() if phase == "initial" else self.final_groups()

    def modified(self):
        I = self.initial_groups()
        return [g for g in self.final_groups() if g not in I]

    # views
    def overview(self, turn):
        s = self.s
        L = [f"WORKING DOCUMENT (persistent; turn {turn}; {s['evicted_turns']} earlier turns removed from your context)"]
        a = s["assessments"]
        L.append("Assessments (group: step=compatibility): " + " | ".join(
            f"{g}: " + (" ".join(f"{k}={v['compatibility']}" for k, v in sorted(a[g].items(), key=lambda kv: int(kv[0])))
                        if a.get(g) else "-") for g in list(self.initial_groups()) + self.modified()))
        for c in CONFIG_IDS:
            for ph in ("initial", "final"):
                G, al = self.groups_of(ph), s["alignments"][c][ph]
                stale = [g for g in al if g not in G]
                L.append(f"Alignment {c}/{ph} ({sum(g in al for g in G)}/{len(G)} set{', stale: ' + ','.join(stale) if stale else ''}): "
                         + " ".join(f"{g}={'?' if g not in al else ('u' if al[g]['step'] is None else al[g]['step'])}"
                                    f"{'*' if g in al and al[g]['ambiguous'] else ''}" for g in G))
        if s["revisions"]:
            L.append("Revisions: " + "; ".join(f"{r['at']} {r['kind']} {r['decision']}" for r in s["revisions"].values()))
        if self.modified():
            L.append("Final groups (after accepted revisions): " + ", ".join(self.final_groups()))
        L.append("Evidence viewed: " + (", ".join(f"{k}" + (f" p{','.join(map(str, sorted(set(v['pages']))))}" if v["pages"] != [1] else "")
                                                for k, v in s["viewed"].items()) or "none"))
        if s["notes"]:
            L.append(f"Notes (latest {min(5, len(s['notes']))} of {len(s['notes'])}; all via view_working notes):")
            L += [f"  [t{n['turn']}] {n['text'][:300]}" for n in s["notes"][-5:]]
        return "\n".join(L)

    def view(self, section):
        s = self.s
        if section == "overview":
            return self.overview("now")
        if section == "notes":
            return "\n".join(f"[t{n['turn']}] {n['text']}" for n in s["notes"]) or "no notes"
        if section == "revisions":
            return json.dumps(list(s["revisions"].values()), indent=0) or "none"
        if section in CONFIG_IDS:
            return json.dumps(s["alignments"][section], indent=0)
        if section in self.initial_groups() or section in self.final_groups():
            return json.dumps({"assessments": s["assessments"].get(section, {}),
                               "assignments": {f"{c}/{p}": s["alignments"][c][p].get(section) for c in CONFIG_IDS
                                               for p in ("initial", "final")}}, indent=0)
        raise ValueError("section: overview, notes, revisions, flexible, fixed or a group id")

    # validation shared by set_alignment and save
    def fixed_problems(self, phase):
        G, al = self.groups_of(phase), self.s["alignments"]["fixed"][phase]
        if any(g not in al for g in G):
            return [f"fixed/{phase}: {sum(g not in al for g in G)} groups not set"]
        seq = [al[g]["step"] for g in G]
        p = []
        if None in seq:
            p.append(f"fixed/{phase}: unmatched groups are not allowed")
        st_ = [x for x in seq if x is not None]
        if any(b < a for a, b in zip(st_, st_[1:])):
            p.append(f"fixed/{phase}: steps must be in note order (non-decreasing over time)")
        if sorted(set(st_)) != list(range(1, self.K + 1)):
            p.append(f"fixed/{phase}: every step 1-{self.K} must have exactly one contiguous run; missing "
                     f"{sorted(set(range(1, self.K + 1)) - set(st_))}")
        return p


# ---------------------------------------------------------------- output assembly (metadata only)
def group_meta(ws, name, clips):
    a, b = ws.clips[ws.pos[clips[0]]], ws.clips[ws.pos[clips[-1]]]
    return {"group": name, "key": f"{clips[0]}..{clips[-1]}", "clips": clips, "start_s": a["start_s"], "end_s": b["end_s"],
            "recording_start_s": a["recording_start_s"], "recording_end_s": b["recording_end_s"]}


def boundary(ws, e):
    c = ws.clips[e + 1]
    return {"edge": e, "time_s": c["start_s"], "recording_time_s": c["recording_start_s"]}


def assemble(W, report, method):
    ws, s, K = W.ws, W.s, W.K
    assess = [{"group": g, "step": int(k), **{f: v[f] for f in ("compatibility", "support", "contradict", "missing",
                                                                 "alternatives", "uncertainty")}}
              for g, d in s["assessments"].items() for k, v in d.items()]
    files = {"compatibility.json": {"configs": [{"id": CONFIG_IDS[c], "assessments": assess} for c in CONFIG_IDS]}}
    al_cfgs, seg_cfgs = [], []
    for c in CONFIG_IDS:
        a_out, s_out = {"id": CONFIG_IDS[c], "start": "dp:vjepa+dino", "notes": "original_v2"}, \
            {"id": CONFIG_IDS[c], "start": "dp:vjepa+dino", "notes": "original_v2"}
        for ph in ("initial", "final"):
            G, al = W.groups_of(ph), s["alignments"][c][ph]
            rows = [{**group_meta(ws, g, cl), "step": al.get(g, {}).get("step"), "alternatives": al.get(g, {}).get("alternatives", []),
                     "ambiguous": bool(al.get(g, {}).get("ambiguous")), "rationale": al.get(g, {}).get("rationale", "")}
                    for g, cl in G.items()]
            used = {r["step"] for r in rows if r["step"] is not None}
            a_out[ph] = {"groups": rows, "unmatched_groups": [r["group"] for r in rows if r["step"] is None and r["group"] in al],
                         "unmatched_steps": [k for k in range(1, K + 1) if k not in used],
                         "unset_groups": [g for g in G if g not in al]}
            segs = rows if c == "flexible" else merge_runs(ws, rows)
            s_out[ph] = {"n_groups": len(segs), "groups": [{k: r[k] for k in ("key", "clips", "start_s", "end_s", "recording_start_s",
                                                                             "recording_end_s", "step", "ambiguous")} for r in segs],
                         "boundaries": [boundary(ws, ws.pos[r["clips"][-1]]) for r in segs[:-1]]}
        al_cfgs.append(a_out)
        seg_cfgs.append(s_out)
    for ph in ("initial", "final"):                 # the fixed configuration adds no boundary of its own
        flex, fix = ({b["edge"] for b in c[ph]["boundaries"]} for c in seg_cfgs)
        assert fix <= flex, (ph, sorted(fix - flex))
    files["alignments.json"] = {"configs": al_cfgs}
    files["final_segmentation.json"] = {"configs": seg_cfgs}
    revs = list(s["revisions"].values())
    acc = [r for r in revs if r["decision"] == "accepted"]
    files["refinements.json"] = {"configs": [{
        "id": CONFIG_IDS["flexible"], "start": "dp:vjepa+dino", "notes": "original_v2",
        "merge_review": [r for r in revs if r["kind"] == "merge"], "split_review": [r for r in revs if r["kind"] == "split"],
        "applied": [{"kind": r["kind"], **boundary(W.ws, r["edge"]), "groups_before": r["groups_before"], "evidence": r["evidence"]}
                    for r in acc],
        "added_boundaries": [boundary(ws, r["edge"]) for r in acc if r["kind"] == "split"],
        "removed_boundaries": [boundary(ws, r["edge"]) for r in acc if r["kind"] == "merge"],
        "modified_groups": W.modified()}]}
    return files, report, method


def merge_runs(ws, rows):
    """Fixed configuration: consecutive groups with the same step form one segment (boundaries only where the
    flexible groups already have one)."""
    out = []
    for r in rows:
        if out and r["step"] is not None and out[-1]["step"] == r["step"]:
            out[-1] = {**out[-1], "clips": out[-1]["clips"] + r["clips"], "key": f"{out[-1]['clips'][0]}..{r['clips'][-1]}",
                       "end_s": r["end_s"], "recording_end_s": r["recording_end_s"], "ambiguous": out[-1]["ambiguous"] or r["ambiguous"]}
        else:
            out.append(dict(r))
    return out


def write_predictions(dirpath, files, report, method, extra=None):
    d = Path(dirpath)
    for name, obj in files.items():
        write_json(obj, d / name)
    (d / "report.md").write_text(report or "")
    write_json({"frozen_predictions": {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in files},
                "method": method or "", **(extra or {})}, d / "manifest.json")


# ---------------------------------------------------------------- agent loop
def parse_calls(text):
    """Qwen tool-call blocks -> ([(name, args)], prose, [errors])."""
    calls, errs = [], []
    for m in re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.S):
        body = m.group(1).strip()
        try:
            if body.startswith("{"):
                o = json.loads(body)
                calls.append((o["name"], o.get("arguments", {})))
                continue
            f = re.search(r"<function=([\w]+)>(.*)</function>", body, re.S)
            name, args = f.group(1), {}
            for k, v in re.findall(r"<parameter=([\w]+)>\n?(.*?)\n?</parameter>", f.group(2), re.S):
                t = TYPES.get(name, {}).get(k)
                args[k] = (json.loads(v) if t in ("array", "object", "integer", "boolean") or (t is None and v[:1] in "[{")
                           else v)
            calls.append((name, args))
        except Exception as e:                                  # malformed block
            errs.append(f"malformed tool call: {str(e)[:120]}")
    if "<tool_call>" in text and not re.search(r"</tool_call>", text):
        errs.append("tool call not closed (reply cut off?)")
    prose = re.split(r"<tool_call>", text)[0].strip()
    return calls, prose, errs


class Agent:
    def __init__(self, ws_src, out, case, max_turns, max_hours, generate=None, tokenizer=None, budget=BUDGET):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        wsdir = self.out / "workspace"
        if not wsdir.exists():                                   # evidence-only copy, read-only
            for f in ("TASK_PROMPT.md", "README.md"):
                (wsdir).mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(ws_src) / f, wsdir / f)
            shutil.copytree(Path(ws_src) / "evidence", wsdir / "evidence")
            for p in wsdir.rglob("*"):
                if p.is_file():
                    p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        if tokenizer is None:
            from transformers import AutoTokenizer
            from qwen_descriptions.infer import MODELS, model_path
            tokenizer = AutoTokenizer.from_pretrained(model_path(MODELS["qwen35"])[0])
        self.tok, self.generate, self.budget = tokenizer, generate, budget
        self.ntok = lambda t: len(self.tok(t, add_special_tokens=False)["input_ids"])
        self.ws = Workspace(wsdir, self.ntok)
        steps = len(re.findall(r"(?m)^Step \d+:", (wsdir / "evidence" / "steps.txt").read_text()))
        self.W = Working(self.out / "state" / "working.json", self.ws, steps)
        self.task = (wsdir / "TASK_PROMPT.md").read_text()
        self.pinned = (SYSTEM_NOTE + "\n\n===== README.md =====\n" + (wsdir / "README.md").read_text()
                       + "\n===== evidence/steps.txt =====\n" + (wsdir / "evidence" / "steps.txt").read_text())
        self.max_turns, self.max_s = max_turns, max_hours * 3600
        self.window, self.log, self.turn = [], [], 0
        self.calls_seen, self.done = [], False

    # tools -----------------------------------------------------------
    def run_tool(self, name, a):
        W, s = self.W, self.W.s
        info = {}
        if name == "list_files":
            return self.ws.list_files(), info
        if name == "read_lines":
            return self.ws.read_lines(a["file"], a["start"], a["count"]), info
        if name == "get_evidence":
            text, units = self.ws.get_evidence(a["id"], a.get("page", 1))
            bid = re.sub(r"\s+", "", a["id"])
            v = s["viewed"].setdefault(bid, {"pages": [], "turns": []})
            info["reread"] = int(a.get("page", 1) or 1) in v["pages"]
            info["reread_in_context"] = info["reread"] and any(
                c["name"] == "get_evidence" and re.sub(r"\s+", "", str(c["args"].get("id"))) == bid
                and int(c["args"].get("page", 1) or 1) == int(a.get("page", 1) or 1) for t in self.window for c in t["calls"])
            v["pages"].append(int(a.get("page", 1) or 1))
            v["turns"].append(self.turn)
            info["evidence_tokens"] = {f"{bid}#{int(a.get('page', 1) or 1)}": sum(u["tokens"] for u in units)}
            info["viewed_key"] = bid
            return text, info
        if name == "view_working":
            return W.view(a["section"]), info
        if name == "note":
            s["notes"].append({"turn": self.turn, "text": str(a["text"])})
            return "noted", info
        if name == "record_assessment":
            g, k = a["group"], int(a["step"])
            if g not in W.initial_groups() and g not in W.modified():
                raise ValueError(f"unknown group {g}")
            if not 1 <= k <= W.K:
                raise ValueError(f"step must be 1-{W.K}")
            if a["compatibility"] not in ("compatible", "partial", "unclear", "incompatible"):
                raise ValueError("compatibility: compatible, partial, unclear or incompatible")
            v1, i1, b1 = self.ws.check_labels(a["support"])
            v2, i2, b2 = self.ws.check_labels(a["contradict"])
            rec = {f: a.get(f) for f in ("compatibility", "support", "contradict", "missing", "alternatives", "uncertainty")}
            rec["turn"] = self.turn
            info.update(overwrite=str(k) in s["assessments"].get(g, {}), labels_valid=len(v1) + len(v2),
                        labels_invalid=i1 + i2, items_without_label=b1 + b2, useful=bool(v1 or v2))
            s["assessments"].setdefault(g, {})[str(k)] = rec
            s["history"].append({"group": g, "step": k, **rec})
            msg = f"recorded {g} step {k}: {a['compatibility']}"
            if i1 + i2:
                msg += f"; these labels do not exist in the evidence: {', '.join(i1 + i2)}"
            if b1 + b2:
                msg += f"; {b1 + b2} item(s) cite no label"
            return msg, info
        if name == "set_alignment":
            c, ph = a["config"], a["phase"]
            if c not in CONFIG_IDS or ph not in ("initial", "final"):
                raise ValueError("config flexible|fixed, phase initial|final")
            G, errs, n = W.groups_of(ph), [], 0
            for x in a["assignments"]:
                g, st_ = x.get("group"), x.get("step")
                if g not in G:
                    errs.append(f"{g}: not a {ph} group")
                    continue
                if st_ is not None and (not isinstance(st_, int) or not 1 <= st_ <= W.K):
                    try:
                        st_ = None if str(st_).lower() in ("null", "none", "unmatched") else int(st_)
                    except ValueError:
                        errs.append(f"{g}: step must be 1-{W.K} or null")
                        continue
                    if st_ is not None and not 1 <= st_ <= W.K:
                        errs.append(f"{g}: step must be 1-{W.K} or null")
                        continue
                if c == "fixed" and st_ is None:
                    errs.append(f"{g}: the fixed configuration has no unmatched groups")
                    continue
                s["alignments"][c][ph][g] = {"step": st_, "alternatives": x.get("alternatives", []),
                                             "ambiguous": bool(x.get("ambiguous")), "rationale": x.get("rationale", ""),
                                             "turn": self.turn}
                n += 1
            info.update(set=n, rejected=len(errs))
            msg = f"set {n} assignment(s) for {c}/{ph}" + (f"; rejected: {'; '.join(errs)}" if errs else "")
            if c == "fixed" and all(g in s["alignments"]["fixed"][ph] for g in G):
                p = W.fixed_problems(ph)
                msg += "; fixed constraint: " + ("satisfied" if not p else "; ".join(p))
            return msg, info
        if name == "record_revision":
            e, before = W.edge_of(a["kind"], a["at"])
            v, inv, _ = self.ws.check_labels(a["evidence"])
            if a["decision"] == "accepted" and not v:
                raise ValueError("an accepted revision must cite at least one existing evidence label")
            key = re.sub(r"\s+", "", a["at"])
            info.update(overwrite=key in s["revisions"], labels_valid=len(v), labels_invalid=inv)
            s["revisions"][key] = {"kind": a["kind"], "at": key, "edge": e, "decision": a["decision"],
                                   "groups_before": before, "evidence": a["evidence"], "reason": a["reason"], "turn": self.turn}
            return (f"recorded {a['kind']} at {key} ({a['decision']}); final groups now: {', '.join(W.final_groups())}"
                    + (f"; labels not in the evidence: {', '.join(inv)}" if inv else "")), info
        if name == "save_predictions":
            p = self.problems()
            if p:
                info["save_rejected"] = len(p)
                return "not saved; fix: " + "; ".join(p[:15]), info
            files, rep, meth = assemble(W, a["report"], a["method"])
            write_predictions(self.out / "predictions", files, rep, meth)
            self.done = True
            return "predictions saved and frozen", info
        raise ValueError(f"unknown tool {name}")

    def problems(self):
        W, s, p = self.W, self.W.s, []
        p += [f"{g}: no compatibility assessment" for g in W.initial_groups() if not s["assessments"].get(g)]
        p += [f"{g} (modified): not re-assessed" for g in W.modified() if not s["assessments"].get(g)]
        for c in CONFIG_IDS:
            for ph in ("initial", "final"):
                G, al = W.groups_of(ph), s["alignments"][c][ph]
                miss, stale = [g for g in G if g not in al], [g for g in al if g not in G]
                if miss:
                    p.append(f"{c}/{ph}: unset {', '.join(miss)}")
                if stale:
                    p.append(f"{c}/{ph}: assignments for groups that no longer exist: {', '.join(stale)}")
        p += W.fixed_problems("initial") + W.fixed_problems("final")
        return p

    # context ---------------------------------------------------------
    def messages(self):
        sysmsg = self.pinned + "\n\n" + self.W.overview(self.turn)
        m = [{"role": "system", "content": sysmsg}, {"role": "user", "content": self.task}]
        for t in self.window:
            m += t["messages"]
        return m

    def render(self, m):
        return self.tok.apply_chat_template(m, tools=TOOLS, add_generation_prompt=True, enable_thinking=False, tokenize=False)

    def fit(self):
        """Evict the oldest whole turns until the prompt fits the budget (the latest turn always stays)."""
        ev = 0
        while True:
            text = self.render(self.messages())
            n = self.ntok(text)
            if n <= self.budget or len(self.window) <= 1:
                return text, n, ev
            self.window.pop(0)
            self.W.s["evicted_turns"] += 1
            ev += 1

    def step(self):
        self.turn += 1
        text, n_in, evicted = self.fit()
        rec = {"turn": self.turn, "prompt_tokens": n_in, "evicted_now": evicted, "window_turns": len(self.window)}
        try:
            reply, s, k_in, k_out, peak = self.generate(text)
        except Exception as e:                                   # e.g. CUDA OOM: stop, keep partial results
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            self.log.append(rec)
            with open(self.out / "turns.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            return False
        rec.update(gen_s=round(s, 1), output_tokens=k_out, runner_input_tokens=k_in, peak_vram_gb=peak,
                   hit_max_tokens=k_out >= MAX_NEW)
        calls, prose, perrs = parse_calls(reply)
        msgs = [{"role": "assistant", "content": prose,
                 "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls[:3]]}]
        rec["calls"], rec["parse_errors"], rec["prose_tokens"] = [], perrs, self.ntok(prose) if prose else 0
        # this turn's results must fit next to the pinned context alone (older turns can always be evicted)
        base = self.ntok(self.render(self.messages()[:2] + msgs))
        room = self.budget - base - 300
        for i, (name, args) in enumerate(calls):
            key = json.dumps([name, args], sort_keys=True)
            c = {"name": name, "args": {k: (v if len(json.dumps(v)) < 200 else f"<{len(json.dumps(v))} chars>") for k, v in args.items()},
                 "repeat_identical": key in self.calls_seen}
            self.calls_seen.append(key)
            if i >= 3:
                res, c["error"] = "error: at most 3 tool calls per reply", "too many calls"
            else:
                try:
                    res, info = self.run_tool(name, args)
                    c.update(info, ok=True)
                except Exception as e:
                    res, c["ok"], c["error"] = f"error: {e}", False, str(e)[:200]
                if self.ntok(res) > room:                        # not kept: the context could not hold it
                    res = (f"not returned: only about {max(0, room)} tokens of context remain for this turn's results; "
                           "request fewer lines or one page per call")
                    c["over_room"] = True
                    if c.pop("evidence_tokens", None):           # withheld: not counted as viewed
                        v = self.W.s["viewed"][c["viewed_key"]]
                        v["pages"].pop(), v["turns"].pop()
                room -= self.ntok(res) + 20
            c["result_tokens"] = self.ntok(res)
            rec["calls"].append(c)
            if i < 3:
                msgs.append({"role": "tool", "content": res})
        if not calls:
            msgs.append({"role": "user", "content": "No valid tool call was found in your reply" + (f" ({'; '.join(perrs)})" if perrs else "")
                         + ". Continue the task with the tools; call save_predictions when your predictions are final."})
        self.window.append({"turn": self.turn, "messages": msgs, "calls": [{"name": n, "args": a} for n, a in calls[:3]]})
        self.log.append(rec)
        self.W.save()
        with open(self.out / "turns.jsonl", "a") as fh:
            fh.write(json.dumps({**rec, "reply": reply}) + "\n")
        return True

    def run(self):
        t0 = time.time()
        stop = "max_turns"
        while self.turn < self.max_turns:
            if time.time() - t0 > self.max_s:
                stop = "max_time"
                break
            if not self.step():
                stop = "error"
                break
            if self.done:
                stop = "saved"
                break
        self.wall_s = round(time.time() - t0, 1)
        if not self.done:                                        # partial results, never presented as final
            files, rep, meth = assemble(self.W, "", "")
            write_predictions(self.out / "predictions_partial", files, rep, meth,
                              {"partial": True, "stopped_by": stop, "turn": self.turn, "missing_or_invalid": self.problems()})
        M = metrics(self, stop)
        write_json(M, self.out / "metrics.json")
        return M


def line_coverage(ws, calls):
    """Evidence reached through read_lines: replays each logged read (deterministic, files read-only)."""
    seen, reread = {}, 0
    for c in calls:
        if c["name"] != "read_lines" or not c.get("ok"):
            continue
        a = c["args"]
        got = {int(m) for m in re.findall(r"^(\d+): ", ws.read_lines(a["file"], a["start"], a["count"]), re.M)}
        f = str(ws.path(a["file"]).relative_to(ws.root))
        reread += len(got & seen.get(f, set()))
        seen.setdefault(f, set()).update(got)
    out = {"lines_read_distinct": {f: len(v) for f, v in seen.items()}, "lines_reread": reread}
    for f, rx, key in (("evidence/groups.txt", r"^## G\d\d\s", "groups_read_fully_by_lines"),
                       ("evidence/junctions.txt", r"^## G\d\d \| G\d\d", "junctions_read_fully_by_lines")):
        lines = (ws.root / f).read_text().splitlines()
        heads = [i + 1 for i, l in enumerate(lines) if re.match(rx, l)] + [len(lines) + 1]
        done = sum(set(range(a, b)) <= seen.get(f, set()) for a, b in zip(heads, heads[1:]))
        out[key] = f"{done}/{len(heads) - 1}"
        out[f + " lines"] = f"{len(seen.get(f, ()))}/{len(lines)}"
    return out


def metrics(ag, stop):
    L, s = ag.log, ag.W.s
    calls = [c for r in L for c in r.get("calls", [])]
    ev = {}
    for c in calls:
        ev.update(c.get("evidence_tokens", {}))
    groups = {re.sub(r"\s+", "", str(c["args"].get("id"))) for c in calls if c["name"] == "get_evidence" and c.get("ok")}
    pages_total = {g: len(ag.ws.pages(g)) for g in ag.W.initial_groups()}
    ass = [c for c in calls if c["name"] == "record_assessment" and c.get("ok")]
    lab_v = sum(c.get("labels_valid", 0) for c in calls)
    lab_i = sum(len(c.get("labels_invalid", [])) for c in calls)
    return {
        "stopped_by": stop, "turns": ag.turn, "wall_s": ag.wall_s,
        "errors": [r["error"] for r in L if "error" in r],
        "generate_s_total": round(sum(r.get("gen_s", 0) for r in L), 1),
        "generate_s_mean": round(sum(r.get("gen_s", 0) for r in L) / max(1, len(L)), 1),
        "prompt_tokens_max": max((r["prompt_tokens"] for r in L), default=0),
        "prompt_tokens_mean": round(sum(r["prompt_tokens"] for r in L) / max(1, len(L))),
        "output_tokens_total": sum(r.get("output_tokens", 0) for r in L),
        "peak_vram_gb_max": max((r.get("peak_vram_gb") or 0 for r in L), default=0),
        "truncated_replies": sum(bool(r.get("hit_max_tokens")) for r in L),
        "coverage": {"groups_viewed": f"{len([g for g in groups if g in pages_total])}/23",
                     "junctions_viewed": f"{len([g for g in groups if '|' in g])}/22",
                     "clips_viewed_separately": len([g for g in groups if ':' in g]),
                     "group_pages_read": f"{len({k for k in ev if k.split('#')[0] in pages_total})}/{sum(pages_total.values())}",
                     "evidence_tokens_read_distinct": sum(ev.values()), "evidence_tokens_total": ag.ws.total_tokens,
                     "read_lines_calls": sum(c["name"] == "read_lines" for c in calls),
                     **line_coverage(ag.ws, calls)},
        "work": {"assessments_recorded": len(ass), "assessments_useful": sum(bool(c.get("useful")) for c in ass),
                 "assessments_overwritten": sum(bool(c.get("overwrite")) for c in ass),
                 "distinct_group_step_assessed": sum(len(v) for v in s["assessments"].values()),
                 "groups_with_assessment": len(s["assessments"]),
                 "alignment_entries": {f"{c}/{p}": len(s["alignments"][c][p]) for c in CONFIG_IDS for p in ("initial", "final")},
                 "revisions": len(s["revisions"]), "notes": len(s["notes"])},
        "calls": {"total": len(calls), "by_tool": {n: sum(c["name"] == n for c in calls) for n in dict.fromkeys(c["name"] for c in calls)},
                  "repeated_identical": sum(c["repeat_identical"] for c in calls),
                  "evidence_reread_still_in_context": sum(bool(c.get("reread_in_context")) for c in calls),
                  "evidence_reread_after_eviction": sum(bool(c.get("reread")) and not c.get("reread_in_context") for c in calls)},
        "invalid": {"replies_without_tool_call": sum(not r.get("calls") for r in L if "error" not in r),
                    "parse_errors": sum(len(r.get("parse_errors", [])) for r in L),
                    "tool_errors": sum(c.get("ok") is False for c in calls),
                    "results_withheld_for_context": sum(bool(c.get("over_room")) for c in calls),
                    "tool_error_messages": [c["error"] for c in calls if c.get("ok") is False][:20]},
        "context": {"evictions": sum(r.get("evicted_now", 0) for r in L), "evicted_turns_total": s["evicted_turns"],
                    "first_eviction_turn": next((r["turn"] for r in L if r.get("evicted_now")), None),
                    "view_working_calls": sum(c["name"] == "view_working" for c in calls)},
        "citations": {"labels_valid": lab_v, "labels_invalid": lab_i,
                      "valid_rate": round(lab_v / (lab_v + lab_i), 3) if lab_v + lab_i else None,
                      "items_without_label": sum(c.get("items_without_label", 0) for c in calls)},
        "prompt_tokens_by_turn": [r["prompt_tokens"] for r in L],
    }


def qwen_generate():
    import torch
    from qwen_descriptions.observe import load_model
    model, meta = load_model()
    tok = model.proc.tokenizer
    stop = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]   # config.json stops at endoftext only

    def gen(text):
        torch.cuda.reset_peak_memory_stats()
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        t0 = time.time()
        out = model.model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=stop)
        new = out[0, ids["input_ids"].shape[1]:]
        reply = tok.decode(new, skip_special_tokens=False).replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        return reply, time.time() - t0, int(ids["input_ids"].shape[1]), len(new), round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return gen, meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--run", default="tool_agent")
    p.add_argument("--max-turns", type=int, default=400)
    p.add_argument("--max-hours", type=float, default=8.0)
    a = p.parse_args()
    out = Path(a.outputs) / a.case / "procedural_alignment" / a.run
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out} already holds a finished run; use a new --run")
    gen, meta = qwen_generate()
    ag = Agent(a.workspace, out, a.case, a.max_turns, a.max_hours, generate=gen, tokenizer=None)
    write_json({"case": a.case, "run": a.run, "workspace_copy": "workspace/ (TASK_PROMPT.md, README.md, evidence/)",
                "budget_tokens": BUDGET, "max_new_tokens": MAX_NEW, "page_tokens": PAGE_TOKENS, "max_turns": a.max_turns,
                "system_note": SYSTEM_NOTE, "tools": TOOLS, "model": meta,
                "not_accessible": ["predictions/ of the workspace", "ground truth", "evaluation outputs", "other runs"]},
               out / "run_config.json")
    M = ag.run()
    print(json.dumps({k: v for k, v in M.items() if k != "prompt_tokens_by_turn"}, indent=1))


if __name__ == "__main__":
    main()
