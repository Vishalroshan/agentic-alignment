# context_test_group_assignment: step assignment for one target segment (V3 global-context experiment)

One template for both arms. Local context: `{{CONTEXT}}` is empty. Global context: `{{CONTEXT}}` holds the
chronological overview of all segments, the frames on either side of every segment boundary and the measured change at
each boundary, all copied from existing evidence (`context_length_test.context_block`). `{{STEPS}}` is the text of the
documented steps used by the existing Qwen V2 run (`notes.load_original`). The target segment is not named or numbered,
so its position is known only from the global context. `step` and `alternatives` are checked in code (a step number
1..K or "unmatched"), so the schema leaves them untyped.

```text
{{RULES}}

TASK: Assign the TARGET video segment below to one step of the operative note, or to "unmatched" if no documented step is supported by its observations.

OPERATIVE-NOTE STEPS (in documented order):
{{STEPS}}
{{CONTEXT}}
TARGET SEGMENT ({{DURATION}} s, {{N_CLIPS}} clips):
{{EVIDENCE}}

Instructions:
- support: up to 5 observations of the TARGET segment that support your step (printed label and exact quote).
- contradict: up to 3 observations that conflict with your step (printed label and exact quote).
- missing: what your step documents that is not observed (each at most 10 words).
- alternatives: up to 3 other plausible step numbers.
- relies_on_order: true if your choice depends on where the segment falls in the documented order of steps, not only on its observed activity.
- context_resolves: whether observations outside the target segment resolve the ambiguity: "resolved", "partly", "not_resolved", or "no_context" if no observations outside the target segment are given.
- confidence: "low", "medium" or "high".
- step: the step number, or "unmatched".
- Reply with one JSON object on a single line, keys in this order: support, contradict, missing, alternatives, relies_on_order, context_resolves, confidence, step. Always end with step.

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,
 "required":["support","contradict","missing","alternatives","relies_on_order","context_resolves","confidence","step"],
 "properties":{
  "support":{"type":"array","maxItems":8,"items":{"type":"object","additionalProperties":false,"required":["label","quote"],
    "properties":{"label":{"type":"string"},"quote":{"type":"string","maxLength":200}}}},
  "contradict":{"type":"array","maxItems":6,"items":{"type":"object","additionalProperties":false,"required":["label","quote"],
    "properties":{"label":{"type":"string"},"quote":{"type":"string","maxLength":200}}}},
  "missing":{"type":"array","maxItems":8,"items":{"type":"string","maxLength":120}},
  "alternatives":{"type":"array","maxItems":6},
  "relies_on_order":{"type":"boolean"},
  "context_resolves":{"enum":["resolved","partly","not_resolved","no_context"]},
  "confidence":{"enum":["low","medium","high"]},
  "step":{}}}
```
