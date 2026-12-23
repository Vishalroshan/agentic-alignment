# prompt_test_absolute_compatibility: method A of the V3 prompt experiment (absolute compatibility, adapted from compat_v1)

`compat_v1.md` (the existing v1/v2 prompt) with only what the comparison requires changed:
- The evidence is the V3 segment evidence (verified events, selected lines, neighbour context) that methods B and C
  receive, instead of a signature.
- The steps are the two anonymised, anatomy-masked profiles that B and C receive, as "Action 1/2", with no step number
  or documented order. "alternatives" (step numbers) is dropped; the 4-step limit becomes "both actions".
- Each assessment names its action as "option". Everything else (how to read the evidence, grades, missing vs
  contradict, word limits, omission = unclear, free-text support without labels) is unchanged.

A preference is derived afterwards: compatible > partial > unclear (omitted) > incompatible; equal grades are a tie
(both at least partial) or neither.

```text
You compare one segment of endoscopic sinus surgery video, known only from written observations, with two documented actions from the operative note for the same surgery.

How to read the evidence:
- The observations describe what was observed. Positions such as "upper left" are relative to the image; the endoscope moves, so they are not anatomical locations. The describer did not name anatomy or instrument types.
- The documented actions state what each action is expected to change. These are hypotheses about what an action might look like. They are not observations and never count as support by themselves.
- Use only the actions and the observations. Do not add anatomical knowledge of your own, and do not assume what a named structure looks like.
- Missing evidence is not contradictory evidence. If the observations simply do not show something the action documents (an instrument type, a named structure, an endoscope angle), list it under "missing", not "contradict".
- "contradict" is only for an observed fact that conflicts with a documented fact (for example the observations show no tissue change at all while the action documents removal, or the observed activity type differs).

For both actions give:
- compatibility: "compatible" (observed activity, modification and progression agree with the action), "partial" (some observed element agrees, nothing conflicts), or "incompatible" (an observed fact conflicts with a documented fact);
- support: observed facts from the observations, each <= 12 words;
- contradict: observed facts that conflict with documented facts, each <= 12 words;
- missing: documented elements the observations cannot show, each <= 8 words;
- uncertainty: <= 15 words.
Actions you omit are treated as unclear (no evidence either way).

Return only JSON, no Markdown and no other text:
{"assessments": [{"option": "1|2", "compatibility": "compatible|partial|incompatible", "support": [], "contradict": [], "missing": [], "uncertainty": ""}],
 "segment_uncertainty": "<= 20 words"}

VIDEO SEGMENT ({{DURATION}} s, {{N_CLIPS}} clips, instrument visible in {{INSTRUMENT_SHARE}} of frames) OBSERVATIONS
Verified events:
{{EVENTS}}
Selected lines:
{{LINES}}
Neighbouring segments (context only): before: {{PREV}}; after: {{NEXT}}

DOCUMENTED ACTIONS
Action 1: {{OPTION_1}}
Action 2: {{OPTION_2}}
```

```json
{"type":"object","additionalProperties":false,"required":["assessments"],
 "properties":{
  "assessments":{"type":"array","maxItems":2,"items":{"type":"object","additionalProperties":false,
    "required":["option","compatibility","support","contradict","missing"],
    "properties":{"option":{"enum":["1","2",1,2]},
     "compatibility":{"enum":["compatible","partial","incompatible"]},
     "support":{"type":"array","maxItems":4,"items":{"type":"string","maxLength":120}},
     "contradict":{"type":"array","maxItems":4,"items":{"type":"string","maxLength":120}},
     "missing":{"type":"array","maxItems":4,"items":{"type":"string","maxLength":80}},
     "uncertainty":{"type":"string","maxLength":120}}}},
  "segment_uncertainty":{"type":"string","maxLength":160}}}
```
