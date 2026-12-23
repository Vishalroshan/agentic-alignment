# anchor_frames/tracking: tracking-based anchor-frame selection (stage 3, "Run C")

Selects the representative **anchor frames** of every micro-clip by tracking the visible anatomy through the clip and
choosing reference frames for good image quality, visibility, spatial coverage and tracking stability. These are the
frames that DINOv2 (`dino_embeddings`) and Qwen (`qwen_descriptions`) look at.

This folder is the exact code of the tissue-tracking project that produced the anchors used in the experiments
("Run C"), copied unchanged except that data paths are configurable. It keeps that project's flat-import layout
(`_project.py` puts `pipeline/`, `core/` and `surgeries/` on `sys.path`).

## Run

```bash
export ANCHOR_TRACKING_ROOT=/path/to/tracking_data     # holds media/clips_b/<case>/clip_NNN.mp4 and receives results/
python anchor_frames/tracking/surgeries/clips_b_v2_4.py step1 case_a       # 15 fps proxies + SAM3 instrument masks (GPU)
bash anchor_frames/tracking/scripts/run_C_clips_b.sh case_a                 # Run C tracking and reference frames (GPU)
aa-anchor-frames case_a --legacy $ANCHOR_TRACKING_ROOT/results              # import as anchors (anchor_frames package)
```

Outputs: `results/clips_b/<case>/{proxy,tool_masks}/` (step 1) and `results/footprints_C_spread_clips_b/<case>/clip_NNN/`
(reference frames `anchors.csv`, `anchors_frame_*.png`, `config.json`, view circle, tracking diagnostics).

## Requirements

GPU; OpenCV, NumPy, SciPy, scikit-image, PyTorch. **SAM3** (instrument masks; Meta "SAM License", install and download
the weights yourself, `SAM3_CKPT`), **CoTracker3** (point tracking, loaded through `torch.hub`
`facebookresearch/co-tracker`). Neither is included.

## Files

- `surgeries/clips_b_v2_4.py`: driver. `step1` (proxies + tool masks), `footprints` (tracking and reference frames).
- `pipeline/01_tool_mask.py`: SAM3 instrument masks, tool intervals, tool tips.
- `pipeline/04_footprint.py`, `pipeline/04_footprint_cotracker.py`: tissue footprint tracking (CoTracker3 + optical
  flow), reference-frame selection and linking.
- `core/`: geometry, tissue regions, motion estimation, multi-tissue footprints, tool-tip estimation.
- `scripts/run_C_clips_b.sh`: the exact Run C settings.
- `tests/`: CPU unit tests.
