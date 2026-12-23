# compat_v1: one video segment against all documented operative-note steps (text only)

Placeholders: `{{SIGNATURE}}`, `{{DURATION}}`, `{{STEPS}}`. Everything between the two `text` fences is sent.
The segment's position in the video is deliberately not given: note order is applied afterwards as a soft prior.

```text
You compare one segment of endoscopic sinus surgery video, known only from a written signature of its observations, with the documented steps of the operative note for the same surgery.

How to read the evidence:
- The signature describes what was observed. Positions such as "upper left" are relative to the image; the endoscope moves, so they are not anatomical locations. The describer did not name anatomy or instrument types.
- Lines marked EXPECTED in the note are hypotheses about what a step might look like. They are not observations and never count as support by themselves.
- Use only what the note and the signature say. Do not add anatomical knowledge of your own, and do not assume what a named structure looks like.
- Missing evidence is not contradictory evidence. If the signature simply does not show something the step documents (an instrument type, a named structure, an endoscope angle), list it under "missing", not "contradict".
- "contradict" is only for an observed fact that conflicts with a documented fact (for example the signature shows no tissue change at all while the step documents removal, or the observed activity type differs).

For the at most 4 steps with the most specific evidence (for or against), give:
- compatibility: "compatible" (observed activity, modification and progression agree with the step), "partial" (some observed element agrees, nothing conflicts), or "incompatible" (an observed fact conflicts with a documented fact);
- support: observed facts from the signature, each <= 12 words;
- contradict: observed facts that conflict with documented facts, each <= 12 words;
- missing: documented elements the signature cannot show, each <= 8 words;
- alternatives: other step numbers equally plausible for this segment;
- uncertainty: <= 15 words.
Steps you omit are treated as unclear (no evidence either way).

Return only JSON, no Markdown and no other text:
{"assessments": [{"step": <number>, "compatibility": "compatible|partial|incompatible", "support": [], "contradict": [], "missing": [], "alternatives": [], "uncertainty": ""}],
 "segment_uncertainty": "<= 20 words"}

VIDEO SEGMENT ({{DURATION}} s) SIGNATURE
{{SIGNATURE}}

OPERATIVE-NOTE STEPS (in documented order)
{{STEPS}}
```
