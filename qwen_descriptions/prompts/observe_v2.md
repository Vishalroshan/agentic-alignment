# Visual observation prompt (observe_v2)

Used by `aa-qwen-describe` with Qwen3.5-9B. One request per event clip; the request is the PREAMBLE, the
BATCH note when an event is split, then each frame as `Frame F<k> (t = <s> s)` followed by the image,
then PROMPT. Times are seconds from the start of the event clip; frame IDs and timestamps are attached
to the observations programmatically from the labels. Greedy decoding, thinking off.

Changes from observe_v1:
- `cavities_openings` is a short text field;
- blood, other visibility limitations and tissue observability are reported per frame;
- per-frame `change_from_previous`, with observed changes separated from possible explanations;
- one tissue field, one instrument field (entry vs interaction region) and no duplicated
  supporting-evidence list (evidence is collected from the cited claims);
- no `time_s` in the response.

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
- Describe only what the supplied frames show. Do not name a surgical step and do not infer the surgeon's objective.
- Give locations relative to the image (for example upper left, centre, lower right, left of the bright ridge). Use an anatomical name only when the image clearly establishes it; otherwise describe what is seen (for example "dark opening", "pale curved bony surface").
- Describe instruments by their visible form (for example "straight metallic shaft", "jawed tip"), not by a guessed name. Distinguish where an instrument enters the view from the region its tip actually touches or works on.
- Report blood, glare, smoke or fogging, and occlusion whenever present, even if slight. Use "clear" only when none of these is visible. Say whether the tissue in view can still be observed.
- Compare each frame with the previous one and report every visible difference: the shape, position or extent of tissue; openings or surfaces that appear or disappear; blood; instrument position. Report a difference even when its cause is unknown.
- Keep observations separate from explanations. "observed_changes" says only what looks different. Possible causes (camera movement, displacement, removal, creation, bleeding, occlusion by an instrument) go in "possible_explanations".
- An opening that becomes visible is not necessarily a newly created opening, and tissue that moves or leaves the view is not necessarily removed. Use "creation" or "removal" only when the frames show it.
- The frames are sparse. Do not claim that an action happened between two frames unless the frames show evidence of it.
- "none visible", "no visible change", "none apparent" and "unclear" are valid answers.
- Cite the labels of the frames that show the evidence for every temporal claim.
- Be concise: each text field is one short phrase of at most about 15 words. Do not repeat the same information in several fields.

Return only one JSON object, with no other text, in exactly this structure:

{
  "frames": [
    {
      "frame": "<label>",
      "tissue": "prominent structures, their spatial relationships, appearance and exposed surfaces",
      "cavities_openings": "visible cavities or openings and their locations, or \"none visible\" or \"unclear\"",
      "instrument": {"entry": "where it enters the view", "interaction_region": "where its tip touches or works, or \"none apparent\""},
      "blood": "none | minor | moderate | heavy",
      "visibility": "glare, smoke, fogging, occlusion or blur, or \"clear\"",
      "tissue_observable": "yes | partly | no",
      "change_from_previous": "visible differences from the previous frame, \"no visible change\", or \"first frame\""
    }
  ],
  "temporal": {
    "observed_changes": [{"description": "...", "frames": ["<labels>"]}],
    "possible_explanations": [{"type": "camera_movement | displacement | removal | creation | bleeding | instrument_occlusion | other", "explanation": "...", "frames": ["<labels>"]}],
    "persistent_structures": [{"description": "...", "frames": ["<labels>"]}],
    "camera_movement": "none_apparent | possible | likely",
    "activity": {
      "interaction_region": "dominant region where instruments work, or \"none apparent\"",
      "actions": [{"action": "contact | grasping | pulling | cutting | suction | removal | other", "certainty": "apparent | clear", "frames": ["<labels>"]}],
      "progression": "how the interaction region moves over time, or \"stationary\"",
      "same_structure_focus": "yes | no | unclear"
    },
    "uncertainties": ["..."]
  }
}

Give exactly one entry in "frames" for every supplied frame, in order. Use "instrument": null when no instrument is visible. Use empty lists where nothing applies.
```
