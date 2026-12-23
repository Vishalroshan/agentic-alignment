# microclips (stage 1)

The pipeline works on a surgery video divided into short, consecutive **micro-clips** (`data/<case>/clips/clip_NNN.mp4`,
in order, tiling the recording). Every later stage refers to clips by their index.

## Generating micro-clips

Micro-clip generation is a separate project: **https://github.com/thrawn737/re_qwen** (not copied here; it has no
license file). According to its README, `slice.py` extracts frames at 3 fps and `qwen_tool_tracking.py` uses
Qwen2.5-VL-3B to detect surgical tools frame by frame and writes the start and end frame of each clip
(`clip_<video>.txt`); `group_with_adaptive_b.py` samples frames within the clips. It runs in its own environments
with its own models (see that repository). Cut the video at those frames to obtain `clip_NNN.mp4` files.

The clips used in the experiments so far were provided as event clips. Where clip edges came from step annotations,
they carry information about step boundaries; results on such clips must be read with that in mind.

## Scripts here

- `verify_timelines.py`: image-based check that `data/<case>/clips/` tile `data/<case>/raw/<case>.mp4` (frame offset
  of the first clip, frame arithmetic).
- `reconstruct_from_clips.py`: rebuild a processed video from the clips when no full recording is available.

The micro-clip index that later stages use (clip -> time span -> embedding rows -> anchors -> descriptions) is built
by `numerical_grouping` (`numerical_grouping/src/numerical_grouping/index.py`).
