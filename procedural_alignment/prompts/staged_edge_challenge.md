# staged_edge_challenge: S4b edge challenger (note-blind; plan 6.5)

Placeholders: `{{RULES}}`, `{{VERDICT}}`, `{{EDGE_VIEW}}`, `{{SCREEN}}`, `{{SCHEMA}}`. `{{EDGE_VIEW}}` is the S4 view
(both sides and the numbers).

```text
{{RULES}}

TASK: A reviewer concluded "{{VERDICT}}" for the cut below. Argue the OPPOSITE conclusion as strongly as the evidence allows, citing lines. Then decide whether the reviewer's conclusion still stands.
Remember: an instrument exchange, camera movement or bleeding alone does not change the activity; a large measurement alone does not prove a change.

{{EDGE_VIEW}}

REVIEWER'S EVIDENCE: {{SCREEN}}

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,"required":["edge","counter_argument","counter_evidence","stands"],
 "properties":{"edge":{"type":"integer"},
  "counter_argument":{"type":"string","maxLength":300},
  "counter_evidence":{"type":"array","maxItems":4,"items":{"type":"object","additionalProperties":false,
    "required":["label","quote"],"properties":{"label":{"type":"string"},"quote":{"type":"string","maxLength":200}}}},
  "stands":{"type":"boolean"}}}
```
