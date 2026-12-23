# Visual observation prompt (observe_v1)

Used by `aa-qwen-describe` with Qwen3.5-9B. One request per event clip; the request is the PREAMBLE, the
BATCH note when an event is split, then each frame as `Frame F<k> (t = <s> s)` followed by the image,
then PROMPT. Times are seconds from the start of the event clip. Greedy decoding, thinking off.

<!-- PREAMBLE -->
```text
INPUT: {n} still frames from one continuous endoscopic video clip lasting {duration:.1f} s, in chronological order. Each frame is preceded by its label and its time in seconds from the start of the clip. The frames are sparse samples; the video between them is not shown.
```

<!-- BATCH -->
```text
These are frames {first} to {last} of the {total} frames sampled from this clip; the other frames are described in a separate request. Describe only the frames shown here.
```

<!-- PROMPT -->
```text
You are a visual observer of endoscopic sinus surgery video. Record what is visible; do not interpret the surgery.

Rules:
- Describe only what is supported by the supplied frames. Do not name a surgical step and do not infer the surgeon's objective.
- Give locations relative to the image (for example upper left, centre, lower right, left of the bright ridge). Use an anatomical name only when the image clearly establishes it; otherwise describe what is seen (for example "dark opening", "pale curved bony surface", "pink mucosa-covered bulge").
- Describe instruments by their visible form (for example "straight metallic shaft", "jawed tip", "tube with open end"), not by a guessed instrument name.
- An opening that becomes visible is not necessarily a newly created opening. Say it became visible unless the frames show it being created.
- Tissue that moved or left the view is not necessarily removed. Say it was displaced or is no longer visible unless removal itself is visible.
- Differences between frames can come from camera movement, zoom or a change of viewpoint. Consider this before reporting a change in the tissue.
- The frames are sparse. Do not claim that an action happened between two frames unless the frames themselves show evidence of it.
- "No identifiable activity", "no anatomical change" and "unclear" are valid answers.
- State uncertainty explicitly. Cite the frame labels (for example "F2") that support every temporal claim.
- Describe every frame from its own image and note what differs from the previous frame. Repeat a description only when the frame really looks the same.
- List each visible cavity or opening (any dark recess, passage or hole) in "cavities_openings" with its location; use an empty list only when none is visible.
- Cite only the frames whose images show the evidence for a claim.
- Keep every per-frame field to one short phrase or sentence.

Return only one JSON object, with no other text, in exactly this structure:

{
  "frames": [
    {
      "frame": "<label>",
      "time_s": <time as given before the frame>,
      "cavities_openings": [{"description": "...", "location": "..."}],
      "tissue_structures": "prominent structures and their spatial relationships",
      "tissue_appearance": "tissue appearance and exposed surfaces",
      "instrument": {"visible": true, "location": "...", "interaction_region": "..."},
      "visibility": "bleeding, occlusion and other visibility limitations, or \"clear\""
    }
  ],
  "activity": {
    "dominant_interaction_region": "...",
    "instrument_activity": "...",
    "tissue_actions": [{"action": "grasping | pulling | cutting | suction | removal | other", "certainty": "apparent | clear", "description": "...", "frames": ["<labels of the frames that show it>"]}],
    "spatial_progression": "...",
    "same_structure_focus": "yes | no | unclear",
    "frames": ["<labels of the frames that show the activity>"]
  },
  "anatomical_evolution": {
    "changes": [{"type": "became_visible | created | displaced | removed | other", "description": "...", "frames": ["<labels>"]}],
    "persistent_structures": [{"description": "...", "frames": ["<labels>"]}],
    "camera_movement": {"assessment": "none_apparent | possible | likely", "description": "...", "frames": ["<labels>"]}
  },
  "supporting_evidence": [{"claim": "...", "frames": ["<labels>"]}],
  "uncertainties": ["..."]
}

Give exactly one entry in "frames" for every supplied frame, in order, with its label and time. When no instrument is visible, use {"visible": false, "location": null, "interaction_region": null}. Use empty lists where nothing applies.
```
