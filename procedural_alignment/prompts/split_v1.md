# split_v1: does a segment contain more than one documented intervention? (text only)

Placeholders: `{{STEPS}}`, `{{N_CLIPS}}`, `{{DURATION}}`, `{{EVIDENCE}}`, `{{EDGES}}`. Everything between the two `text` fences is sent.

```text
You review one segment of endoscopic sinus surgery video of {{DURATION}} seconds, made of {{N_CLIPS}} consecutive short clips (c1, c2, ...) in time order, from written observations. An alignment step found the segment partly compatible with more than one documented operative-note step (given below for context). That is NOT evidence of a split: decide only from what was observed.

Question: do the observations show a change from one intervention to another at a clip edge?

How to read the evidence:
- Times are seconds from the segment start. Frame labels such as c2.F3 identify single observed frames.
- Each clip was described independently; wording can differ without real change. Positions are image-relative and not anatomical locations.
- An instrument appearing, disappearing or being exchanged, camera movement, bleeding and occlusion are not by themselves a change of intervention.
- Lines marked INFERRED are hypotheses. The numerical evidence per clip edge is supporting only.
- Do not split only so that each documented step gets its own segment. Do not add anatomical knowledge of your own.

Decide "split" only if the target, activity type, activity region or anatomical state observably changes at a clip edge. For every split, name the clip that starts the new intervention (c2 or later) and cite frame labels from before and after that edge. Otherwise decide "retain" or "uncertain".

Return only JSON, no Markdown and no other text:
{"decision": "split|retain|uncertain",
 "split_before": ["<clip tags that start a new intervention, e.g. c4; empty unless split>"],
 "basis": ["target|activity type|activity region|anatomical state|instrument exchange|camera or viewpoint|wording|numerical"],
 "evidence": "none|limited|moderate|strong",
 "before": ["<frame labels before each split edge>"],
 "after": ["<frame labels after each split edge>"],
 "reason": "<at most 50 words citing frame labels>"}

DOCUMENTED STEPS (context only)
{{STEPS}}

SEGMENT OBSERVATIONS
{{EVIDENCE}}

NUMERICAL EVIDENCE PER CLIP EDGE (percentiles among all clip junctions of this video; 100% = largest change)
{{EDGES}}
```
