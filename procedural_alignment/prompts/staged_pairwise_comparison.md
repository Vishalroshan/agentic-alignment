# staged_pairwise_comparison: S6 pairwise judge (order-blind; plan 6.6)

Changed after the pilot: the reply is one line with keys in a fixed order ending in `winner` (15 of 66 pilot
replies stopped before `winner`).

Placeholders: `{{RULES}}`, `{{DURATION}}`, `{{N_CLIPS}}`, `{{INSTRUMENT_SHARE}}`, `{{EVENTS}}`, `{{LINES}}`, `{{PREV}}`,
`{{NEXT}}`, `{{OPTION_1}}`, `{{OPTION_2}}`, `{{SCHEMA}}`. Options are anatomy-masked step profiles with no step
number, name or position.

```text
{{RULES}}

TASK: Which of two documented surgical actions is better supported by the observations of ONE video segment? You are not told the order of the actions and must not guess it. Do not use the names of anatomy or instruments; judge only the kind of visible change.

SEGMENT ({{DURATION}} s, {{N_CLIPS}} clips, instrument visible in {{INSTRUMENT_SHARE}} of frames):
Verified events:
{{EVENTS}}
Selected lines:
{{LINES}}
Neighbouring segments (context only): before: {{PREV}}; after: {{NEXT}}

OPTION 1: {{OPTION_1}}
OPTION 2: {{OPTION_2}}

Instructions:
- For each option, list the observed lines that show its expected change (support) and what it expects that is not observed (missing).
- contradiction: only an observed fact that conflicts with the option's stated expectation (cite both).
- winner: "1", "2", "tie" if equally supported, "neither" if no observation supports either.
- If you need specific lines that are not shown, list up to 8 labels in need_more_evidence and still answer.
- Reply with one JSON object on a single line, keys in this order: support_1, support_2, missing_1, missing_2, contradiction, confidence, need_more_evidence, winner. Always end with winner.

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,
 "required":["support_1","support_2","missing_1","missing_2","contradiction","confidence","need_more_evidence","winner"],
 "properties":{
  "support_1":{"$ref":"#/$defs/cites"},"support_2":{"$ref":"#/$defs/cites"},
  "missing_1":{"type":"array","maxItems":4,"items":{"type":"string","maxLength":120}},
  "missing_2":{"type":"array","maxItems":4,"items":{"type":"string","maxLength":120}},
  "contradiction":{"type":"array","maxItems":2,"items":{"type":"object","additionalProperties":false,
    "required":["option","label","observed_quote","expected_quote"],"properties":{
     "option":{"enum":["1","2"]},"label":{"type":"string"},
     "observed_quote":{"type":"string","maxLength":200},"expected_quote":{"type":"string","maxLength":200}}}},
  "confidence":{"enum":["low","medium","high"]},
  "need_more_evidence":{"type":"array","maxItems":8,"items":{"type":"string"}},
  "winner":{"enum":["1","2","tie","neither"]}},
 "$defs":{"cites":{"type":"array","maxItems":4,"items":{"type":"object","additionalProperties":false,
   "required":["label","quote"],"properties":{"label":{"type":"string"},"quote":{"type":"string","maxLength":200}}}}}}
```
