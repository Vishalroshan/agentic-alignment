# Qwen descriptions (stage 5)

- **Purpose:** Structured, timestamped text descriptions of every clip by Qwen3.5-9B (frames + temporal changes), cached once.
- **Inputs:** `data/<case>/clips/` and the anchor frames
- **Outputs:** `outputs/<case>/qwen_descriptions/v1/observations.jsonl`
- **Usage:** `aa-qwen-describe --cases case_a`, `aa-qwen-describe-report RUN_DIR`
- **Status:** run on real cases (GPU)

## Details

Future standalone project for visual observations of surgical video. It holds two parts:
- the observation pipeline, which uses Qwen3.5-9B to build a reusable cache of timestamped descriptions for every event clip;
- the model-selection experiment that chose that model (below).

It has no fine-tuning, no reasoning agent and no step prediction. Ground truth, step-labelled folders, operative notes and V-JEPA rankings are never inputs.

## Observation pipeline (Qwen3.5-9B, `observe_v2`)

Run it in the `vlm_qwen35` environment. It uses the comparison experiment's runner (`infer.Qwen35`), checkpoint and settings:
- INT8 language model, BF16 vision, `sdpa` attention;
- greedy decoding, thinking off;
- `max_new_tokens` of 4096, because the output includes per-frame JSON.

The model is loaded once per process. The PyTorch memory cap is the smaller of 94% of the GPU and the memory free at load time, so memory held by other programs causes a recorded out-of-memory error instead of a silent spill into shared memory.

```bash
conda activate vlm_qwen35
aa-qwen-describe --pilot                              # six review clips -> outputs/<case>/qwen_descriptions/pilot/
aa-qwen-describe --clips case_b/clip_029 --run pilot_v2   # selected events -> outputs/<case>/qwen_descriptions/pilot_v2/
aa-qwen-describe --cases case_b case_c case_a case_d  # every event      -> outputs/<case>/qwen_descriptions/v1/
aa-qwen-describe-report outputs/case_b/qwen_descriptions/v1   # rebuild report.html from the cache (any env)
```

**Inputs per event clip.** One request per event; events with more than 12 frames are split into near-equal requests that share one frame.
- **Run C anchors:** the imported anchor PNGs from `outputs/<case>/anchor_frames/v1`, unmodified (1280×720), with their verified surgery timestamps.
- **Supplementary start / end:** the earliest or latest usable frame of the clip. It is added when the first or last anchor is more than 1 s from that frame.
- **Fallback:** for clips without anchors, 5 usable frames spread evenly over the clip.
- **Usable frame:** mean grey above 20 and sharpness (Laplacian variance) at least half the clip median.
- **Decoding:** supplementary and fallback frames are decoded from the clip and resized to the anchor resolution. They are not saved.
- **Not used:** activity overlays and full-video inference.

The model sees each frame as `Frame F<k> (t = <seconds from clip start>)`. The prompt is in `prompts/observe_v2.md`; `observe_v1.md` is kept because the first pilot was generated with it. The model returns:
- **for each frame:** `tissue`, `cavities_openings` (text, may be "none visible" or "unclear"), `instrument` (`entry` vs `interaction_region`, or null), `blood` (none/minor/moderate/heavy), `visibility`, `tissue_observable` and `change_from_previous`;
- **across frames (`temporal`):** `observed_changes` (what looks different, reported even when the cause is unknown), `possible_explanations` (typed causes such as camera movement, displacement, removal, creation or bleeding), `persistent_structures`, `camera_movement`, `activity` (interaction region, actions with certainty, progression, same-structure focus) and `uncertainties`. Every claim cites frame labels.

Timestamps are never requested from the model. Frame IDs, event-relative times and surgery times are attached from the labels.

**Validation.** Each response is checked; a record is `ok` only if no errors were found, `invalid` if any were, and `failed` if inference raised. These count as errors:
- invalid JSON;
- missing keys;
- a supplied frame without an observation, or an observation of an unsupplied frame;
- a citation of an unsupplied frame label;
- truncation at `max_new_tokens`.

Enum values outside the prompt's lists and claims that cite no frames are kept as warnings.

**Outputs** (local, gitignored) in `outputs/<case>/qwen_descriptions/<run>/`:
- **`observations.jsonl`:** one record per event, holding:
  - the event's surgery start/end;
  - the input frames: label, frame ID, source, clip and surgery time, usability and anchor problems;
  - start/end coverage;
  - `frame_observations`, with labels resolved to frame IDs and times;
  - `temporal_observations`, one per request, plus `supporting_evidence` collected from every cited claim and resolved to frame IDs, event-relative and surgery time intervals;
  - per-request raw response, JSON mode, errors, warnings, timing, tokens and peak VRAM;
  - status.
- **`manifest.json`:** model settings and versions, prompt version and SHA-256, input rules, provenance, coverage counts and inference statistics.
- **`report.html`:** each event's frames beside their observations, the temporal observations, validation messages and raw responses. Anchor PNGs and clips are linked by relative path; supplementary and fallback frames are shown from the clip at their timestamp.

Re-running skips cached events whose prompt is unchanged. `--retry-failed` reruns events that are not `ok`. Tests: `python -m pytest -q qwen_descriptions/tests`.

## Experiment: `vlm_comparison` v1

| Model | Weights used | Why |
|---|---|---|
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | general-purpose baseline |
| SurgVidLM | `jwang01/surgvidlm`, subfolder `surgvidlm-stage1` (Qwen2-VL-7B fine-tune) | surgical-domain video model |
| Hulu-Med-7B | `ZJU-AI4H/Hulu-Med-7B` (Qwen2.5-7B + SigLIP, remote code) | medical-domain model |

SurgVidLM uses its stage-1 checkpoint. This is the authors' video-description model, and it runs with stock `Qwen2VLForConditionalGeneration`. Stage 2 cannot be used here: it needs the authors' forked transformers (a `full_videos` input) and a stage-1 description of the full surgical video as context, and this experiment describes single clips.

**Memory.** In BF16 the weights are 19.3, 16.6 and 16.1 GB, which does not fit a 16 GB GPU together with visual inputs. All three therefore use the same scheme:
- INT8 weights for the language model (bitsandbytes LLM.int8). bitsandbytes casts activations to FP16 for the INT8 matmul;
- vision encoders, projectors and `lm_head` kept in BF16;
- `sdpa` attention;
- one model loaded per process.

Decoding is greedy with `max_new_tokens=1536` for all models, and thinking modes are off. PyTorch is capped at 94% of GPU memory, so an overflow raises a recorded OOM instead of spilling into WSL shared memory, which runs very slowly.

**Environments.** These were cloned from `tis_seg`, so they share its torch 2.11 + cu128 build; `tis_seg` itself is unchanged. Checkpoints go in the Hugging Face cache, not the repo.

| Environment | Added packages | Used by |
|---|---|---|
| `vlm_qwen35` | transformers 5.26, bitsandbytes 0.50.2, qwen-vl-utils, av | Qwen3.5 |
| `vlm_qwen2` | transformers 4.51.2 (as pinned by Hulu-Med), accelerate 1.7, bitsandbytes 0.50.2, qwen-vl-utils 0.0.9, decord | Hulu-Med, SurgVidLM |

In each environment, install `python -m pip install --no-deps -e ./dino_embeddings -e ./qwen_descriptions`.

**Runtime adaptations.** These are applied in `infer.py`. No downloaded file is edited, and none changes what the model computes:
- **Hulu-Med vision encoder.** It expects flash-attn variable-length attention, and flash-attn is not available for this GPU/torch build. Its SDPA fallback builds one dense mask over every patch, about 110 GiB for a 5 s 1080p clip. Instead, attention is run per frame/image with SDPA's fused kernel. On random inputs this matched the original masked SDPA to 6e-8 in FP32 (BF16: 2e-3).
- **Hulu-Med logits.** Its remote-code `forward` does not expose `logits_to_keep`, so `generate()` would compute logits for the whole prompt. Only the last position is computed, which gives the same greedy output.
- **Hulu-Med images.** The processor hashes its inputs with `json.dumps`, so it accepts image paths but not PIL objects. Images are written to a temporary folder for each call.
- **Qwen3.5 video decoding.** transformers 5.26 hard-codes torchcodec, which is not installed, and torchvision's decoder was removed in 0.26. Videos are decoded with transformers' own PyAV loader and the processor's unchanged frame sampling.

**Test data.** `experiments/vlm_comparison/manifest.json` lists 18 event clips (9 from case_b, 9 from case_a) with their Run C anchor IDs. The clips were chosen from label-free statistics and visual inspection; the tags in the manifest record the experimenter's impression and are not shown to the models.

**Inputs.** All models receive identical inputs, and the common prompt is in `experiments/vlm_comparison/prompt.md`.
- **E1:** the anchor frames in order. Each frame is cropped to the Run C view-circle square, resized to 448 px and preceded by its frame ID and clip time.
- **E2:** as E1, with each frame followed by an "activity overlay" copy where an estimate exists. The overlay outlines the region near the anchor's Run C activity tips, recovered as in `dino_embeddings` v2.
- **E3:** the original clip, sampled through each model's documented video interface:
  - Qwen3.5: 2 fps at the processor's default pixel budget;
  - Hulu-Med: 1 fps with `max_frames=1800` (model card);
  - SurgVidLM: 2 fps at 224×224 maximum pixels (authors' inference script).

  The frames and resolution actually used are recorded per response.

```bash
aa-vlm-compare      # every model in its environment, resumes from cache, then writes the report
aa-vlm-report       # regenerate outputs/vlm_comparison/v1/report.html from cached responses only
```

**Outputs (local, gitignored).** Everything is written under `outputs/vlm_comparison/v1/`:
- `responses/<model>/<config>/<case>__<clip>.json`, holding the raw reply, status/error, generation time, peak VRAM, token counts and the input actually used;
- `responses/<model>/model_info.json`, holding the revision, quantization, versions and load VRAM;
- `report.html`, which shows the videos and anchor frames by relative link, embeds small overlays, puts the responses side by side, lists measured quantities, and has manual 0–2 rubric selects with JSON export.

No accuracy score is computed automatically. Tests: `python -m pytest -q qwen_descriptions/tests`.
