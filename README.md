# Agentic surgical step alignment

Research code that lines up the steps documented in a surgeon's **operative note** with the **video** of the same
endoscopic sinus surgery. It answers "which part of the video shows which documented step?" without training on
annotated video. Pretrained vision models and a vision-language model (Qwen3.5-9B) describe and compare short pieces
of the video. A text-only reasoning stage then matches the descriptions to the note, under fixed, inspectable rules.

The repository contains **code and documentation only**: no videos, frames, notes, annotations, embeddings or model
outputs (see [Privacy](#what-is-not-included-privacy)). A small, fully synthetic example runs on a CPU in a few
seconds ([Synthetic example](#synthetic-example)).

## Pipeline

```
 surgery video                                              operative note (PDF)
      │                                                            │
 [1] micro-clips ── short consecutive clips                  [8] note steps ── ordered step list (Qwen, then reviewed)
      │                                                            │   └─ note densification (expected visual signature)
      ├─[2] V-JEPA embeddings ─► boundary proposals (RBF-MMD)      │
      ├─[3] anchor frames (instrument/tissue tracking)             │
      │       └─[4] DINO embeddings (appearance of anchors)        │
      └─[5] Qwen descriptions (text per clip, from anchors)        │
                     │                                             │
 [6] numerical grouping ── over-segmented groups from V-JEPA + DINO change scores
                     │                                             │
 [7] semantic refinement ── Qwen reads descriptions; merges/splits groups under fixed rules
                     │                                             │
 [9] procedural alignment ◄────────────────────────────────────────┘
       Qwen rates each group against each documented step; ordered dynamic programming assigns steps;
       one note-guided merge/split round; "+fixed" = exactly one segment per step
                     │
[10] evaluation ── the only code that reads the annotations, after predictions are frozen
```

| # | stage | folder | what it does | status |
|---|---|---|---|---|
| 1 | micro-clips | [`microclips/`](microclips/) | the video as ordered short clips; generation is external ([re_qwen](https://github.com/thrawn737/re_qwen/tree/master)); timeline checks here | experiment clips made with re_qwen (see [Limitations](#limitations)) |
| 2 | V-JEPA embeddings | [`vjepa_embeddings/`](vjepa_embeddings/) | V-JEPA 2.1 video features over time | run on real cases |
| 2 | boundary proposals | [`boundary_proposals/`](boundary_proposals/) | RBF-MMD change score between 16 s windows, candidate boundaries | run on real cases |
| 3 | anchor frames | [`anchor_frames/`](anchor_frames/) | representative frames per clip from instrument (SAM3) and tissue tracking (CoTracker3, SAM2, optical flow) | run on real cases |
| 4 | DINO embeddings | [`dino_embeddings/`](dino_embeddings/) | DINOv2 features of the anchor frames (whole view, anatomy only, operated region) | run on real cases |
| 5 | Qwen descriptions | [`qwen_descriptions/`](qwen_descriptions/) | structured, timestamped description of every clip (Qwen3.5-9B); also the model comparison that chose Qwen | run on real cases |
| 6 | numerical grouping | [`numerical_grouping/`](numerical_grouping/) | groups of consecutive clips from V-JEPA + DINO change scores (CPD / agglomerative / DP; `dp:vjepa+dino` is used downstream) | run on real cases |
| 7 | semantic refinement | [`semantic_refinement/`](semantic_refinement/) | Qwen summarises each group and compares neighbours; rule-checked merges and splits | run on real cases |
| 8 | note steps | [`note_steps/`](note_steps/) | ordered steps from the note (Qwen), then a manual rule-based review | run on real cases |
| 8 | note densification | [`note_densification/`](note_densification/) | expected visual signature per step, grounded in note quotes | run on real cases; used by v1 alignment only |
| 9 | procedural alignment | [`procedural_alignment/`](procedural_alignment/) | step assignment of the refined groups; Opus workspace exporters; v3 staged reasoning and tool agent | v1/v2 run on real cases; v3 experimental |
| 10 | evaluation | [`evaluation/`](evaluation/) | boundary and step-assignment metrics against annotations | run on real cases |
| – | earlier approaches | [`experiments/`](experiments/) | `earlier_reasoning` (its evidence helpers are still used by stage 7), `sequence_alignment`, `blind_segmentation` | superseded / stopped |

Each folder's README states its purpose, inputs, outputs and usage at the top, followed by the method details. File
formats and the data layout: [`docs/data_formats.md`](docs/data_formats.md).

## Versions

The history has one commit per version of the method, each tagged:

| tag | what changed | why |
|---|---|---|
| `v1-qwen-baseline` | first complete pipeline, stages 1–10. Qwen alignment in four configurations ({cpd:vjepa, dp:vjepa+dino} × {original note steps, densified notes}); Opus workspace exporter v1; blind segmentation and earlier approaches | baseline |
| `v2-matched-evidence` | note steps re-extracted (`extract_v2`: adds two steps the v1 extraction missed, local anaesthetic infiltration and nasal packing); the Opus workspace (v2) holds exactly the evidence texts Qwen received, rendered by Qwen's own code (prompt-hash parity); "+fixed" decoding with exactly one contiguous segment per documented step; review videos | v1 dropped documented steps, and Opus v1 saw more evidence than Qwen, so the two models could not be compared fairly |
| `v3-qwen-reasoning` | staged reasoning (`staged_reasoning.py`, `staged_rules.py`): the task split into small Qwen questions combined by a deterministic decoder; tool-calling agent (`tool_agent.py`): Qwen does the Opus workspace task itself; three one-off experiments in `procedural_alignment/.../experiments/` | test whether a 9B model can do the Opus-style reasoning when the task is decomposed. **Experimental:** pilot window / smoke test only |
| (latest commit) | this README, `docs/`, synthetic example; evaluation of "+fixed" configurations fixed; evaluation output folders renamed to the stage names | documentation |

`git checkout v2-matched-evidence` gives the code exactly as used for that version. The prompts that were used are
in each stage's `prompts/` folder; the manifests of real runs record their SHA-256.

**Opus experiments.** `procedural_alignment/opus/` exports an evidence-only workspace (task prompt, data dictionary,
evidence files) for Claude Opus, which then performs the alignment itself, as an agent. The exporters and templates
are included; the Opus transcripts and predictions are not.

## Install

Python 3.12, Linux, one NVIDIA GPU with 16 GB (development used an RTX 5060 Ti 16 GB; Qwen INT8 needs about 11 GB, so
run one Qwen job at a time). The experiments used two conda environments: vision and Qwen.

```bash
# vision: stages 1–4 and 10
conda create -n aa-vision python=3.12 && conda activate aa-vision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128      # tested: torch 2.11
pip install numpy==1.26.4 scipy opencv-python scikit-image matplotlib timm einops pytest
pip install --no-deps -e ./common -e ./vjepa_embeddings -e ./boundary_proposals -e ./anchor_frames \
    -e ./dino_embeddings -e ./evaluation

# Qwen: stages 5–9 (text stages read cached descriptions; no video)
conda create -n aa-qwen python=3.12 && conda activate aa-qwen
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.26.0 bitsandbytes==0.50.2 accelerate numpy==1.26.4 scipy matplotlib pillow \
    opencv-python pymupdf pytest
pip install --no-deps -e ./common -e ./qwen_descriptions -e ./experiments/earlier_reasoning \
    -e ./numerical_grouping -e ./semantic_refinement -e ./note_steps -e ./note_densification \
    -e ./procedural_alignment -e ./evaluation -e ./experiments/sequence_alignment
```

Anchor tracking (`anchor_frames/tracking/`) is a plain script folder (no install); it also needs the `sam3` and SAM2
packages. Every command below has `--help`.

### Models (not included; download them yourself)

| model | used by | how it is loaded | license (check before use) |
|---|---|---|---|
| V-JEPA 2.1 ViT-L/16, 384 px | stage 2 | checkout of the V-JEPA 2 repository (`--repo` / `VJEPA_REPO`) + encoder checkpoint (`--checkpoint` / `VJEPA_CKPT`) | code mostly MIT, some parts Apache 2.0; check the checkpoint's terms |
| SAM3 | stage 3 (instrument masks) | `sam3` package, weights at `SAM3_CKPT` | Meta "SAM License" |
| SAM2.1 hiera-large | stage 3 (tissue prompts) | repository at `SAM2_REPO` with `checkpoints/` | Apache 2.0 |
| CoTracker3 | stage 3 (point tracking) | `torch.hub` `facebookresearch/co-tracker` | CC BY-NC 4.0 (non-commercial) |
| DINOv2 ViT-B/14 (+registers; depth head for tracking) | stages 3–4 | `torch.hub` `facebookresearch/dinov2` | Apache 2.0 |
| Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | stages 5, 7–9 | Hugging Face `transformers`, INT8 (bitsandbytes), greedy, thinking off | Apache 2.0 |
| Qwen2.5-VL-3B | stage 1, external re_qwen repository only | see that repository | see that repository |

## Running a case

Put the inputs under `data/<case>/` (layout in [`docs/data_formats.md`](docs/data_formats.md)) and run from the
repository root. Each stage writes `outputs/<case>/<stage>/<run>/`. Most stages refuse to overwrite a finished run,
and the model stages resume from their request cache. The commands below are the ones the versioned runs used;
`case_a` is a placeholder.

```bash
# --- vision environment ---
python microclips/verify_timelines.py --out outputs/timeline_checks/v1 case_a          # 1: clips tile the recording
aa-vjepa --video data/case_a/raw/case_a.mp4 --repo $VJEPA_REPO --checkpoint $VJEPA_CKPT \
    --out-dir outputs/case_a/vjepa/v1                                                    # 2 (GPU)
aa-boundaries --case case_a --cache outputs/case_a/vjepa/v1 \
    --out-dir outputs/case_a/boundary_proposals/v1 --plot                                # 2 (CPU)
export ANCHOR_TRACKING_ROOT=/path/to/tracking_data     # media/clips_b/case_a/clip_NNN.mp4 (= data/case_a/clips)
python anchor_frames/tracking/surgeries/clips_b_v2_4.py step1 case_a                    # 3: proxies + SAM3 masks (GPU)
bash anchor_frames/tracking/scripts/run_C_clips_b.sh case_a                             # 3: tracking, reference frames (GPU)
aa-anchor-frames case_a --legacy $ANCHOR_TRACKING_ROOT/results                          # 3: import as anchors
aa-dino-embeddings case_a && aa-dino-embeddings-local case_a                            # 4 (GPU)

# --- Qwen environment ---
aa-qwen-describe --cases case_a                       # 5: descriptions of every clip (GPU, hours)
aa-numerical-grouping --case case_a                   # 6 (CPU)
aa-semantic-refinement --case case_a                  # 7 (GPU, text only)
aa-note-steps --cases case_a                          # 8: -> note_steps/v1/steps.json; review -> steps_reviewed.json
aa-densify-notes --case case_a && aa-densify-notes-v2 --case case_a        # 8: only for the densified-note variant
aa-procedural-alignment --case case_a                                         # 9: v1 (original + densified notes)
aa-procedural-alignment --case case_a --run v2 --notes-run v2 --variants original   # 9: v2 (extract_v2 steps)

# --- evaluation (after predictions are frozen; needs data/<case>/ground_truth and configs/) ---
aa-evaluate-numerical-grouping case_a
aa-evaluate-semantic-refinement case_a
aa-evaluate-procedural-alignment case_a               # add --run v2 for the v2 alignment
```

Notes:
- The `note_steps/<run>/steps_reviewed.json` file is `steps.json` after a manual, rule-based review (conventions are
  recorded in its `provenance`). No script produces it.
- For the three earliest cases, stage 2 used earlier V-JEPA caches that had been computed with instrument masks.
  `aa-vjepa-register` links such a cache with provenance, and `aa-vjepa-prepare` rebuilds its masked input
  ("masks run") from a video and the tracking outputs. Re-extraction was checked numerically against one earlier
  cache (`scripts/run_vjepa_and_boundaries.sh validate`). With `--video` there are no instrument masks, so the
  anatomy trajectory equals the full trajectory.
- Stage 9 v3 (experimental): `python -m procedural_alignment.staged_reasoning --help` and
  `python -m procedural_alignment.tool_agent --help`.
- Review video of an alignment: `python scripts/render_alignment_review.py case_a v2` (see
  [`scripts/README.md`](scripts/README.md)).

## Synthetic example

```bash
bash examples/synthetic/run.sh            # Qwen environment (or any env with the stage packages); CPU only
```

`make_case.py` writes a fully synthetic case into the git-ignored `work/synthetic/`: 12 clips of 10 s in three planted
steps, template descriptions, a deliberately over-segmented numerical grouping (5 groups), three generic note steps
and a matching synthetic annotation. `run_example.py` then runs the **real** semantic-refinement and
procedural-alignment code, with Qwen replaced by a scripted function through the `generate=` hook both stages
accept. The function only matches region names in the synthetic text. Last, the real evaluation commands run. Expected
result: the 5 groups are merged into 3, each assigned to its step, with boundary F1 = 1.0. This exercises the file
formats, caching, rules, alignment and evaluation code; it says nothing about how well the models perform. It starts
from stage-6 outputs, because stages 1–5 need video and GPU models.

## Tests

```bash
for m in common vjepa_embeddings boundary_proposals anchor_frames anchor_frames/tracking dino_embeddings tests \
         qwen_descriptions numerical_grouping semantic_refinement note_steps note_densification \
         procedural_alignment evaluation experiments/earlier_reasoning experiments/sequence_alignment; do
  python -m pytest -q "$m" || echo "FAILED: $m"
done
```

Run each folder separately: the folder names equal the package names, which confuses a single combined pytest run.
All tests run on a CPU without model weights. Tests that need a real case's outputs are skipped when those are absent
(so they are always skipped in a fresh clone).

## Limitations

- **Micro-clips.** The experiment clips were produced with the external re_qwen tool-tracking segmentation. That
  code is not part of this repository, and the clip edges were not evaluated on their own (for example, against
  annotated step changes). Every later stage depends on them.
- **Few cases.** Development used a handful of surgeries; prompts and rules were developed mainly on one case. No
  result here is a validated performance estimate. The v2 alignment has not yet been evaluated against annotations,
  and v3 is a pilot.
- **Manual step.** The reviewed note steps are corrected by hand (rule-based), so stage 8 is not fully automatic.
- **Upstream dependencies.** Anchor frames come from the tissue-tracking code (`anchor_frames/tracking/`). A case
  without tracking results has no anchors, and so no DINO features or Qwen descriptions from anchors.
- **Case-specific defaults.** Some commands default to the study's case list (e.g. `--cases` choices); pass the case
  explicitly. The evaluation code contains the annotation step-label vocabulary (class names, not per-case data).
- **Hardware.** Tested on one 16 GB GPU; the Qwen stages take hours per case.

## What is not included (privacy)

Not in this repository or its history: patient videos and frames, operative notes, annotations, embeddings, model
descriptions and responses, predictions, evaluation results, review videos, case identifiers (cases appear as
`case_a` … `case_e`), the `configs/*.json` files (case-specific ground-truth settings), the Opus workspaces and
transcripts, model checkpoints and third-party code. Clinical data and derived artifacts stay outside the repository;
`.gitignore` excludes `data/`, `outputs/`, `work/`, model folders, logs and data file types.

## License

MIT (see [`LICENSE`](LICENSE)). The license covers this repository's code only. Third-party models keep their own
licenses (table above): CoTracker3 is non-commercial (CC BY-NC 4.0), and SAM3 has its own Meta license.
