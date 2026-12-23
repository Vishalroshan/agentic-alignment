# staged_audit: S8 sequence auditor (plan 6.7). Flags only; never relabels.

Placeholders: `{{RULES}}`, `{{STEPS}}`, `{{SEQUENCE}}`, `{{MAX_FLAGS}}`, `{{SCHEMA}}`.

```text
{{RULES}}

TASK: Review a proposed alignment between video segments (in time order) and documented steps (in documented order). Do NOT relabel anything. Flag at most {{MAX_FLAGS}} items that deserve a closer local check.

STEPS (documented order; observability):
{{STEPS}}

ALIGNMENT (one line per segment):
{{SEQUENCE}}

Flag types:
- "order_override_check": a segment's label differs from its visually best step by a large margin.
- "boundary_check": two neighbouring segments with the same label but different event codes, or different labels but the same codes.
- "unmatched_check": an observable step left unmatched although a segment shows its event types, or a segment with modification events left unmatched.
For each flag, give the segment ids and the labels of lines that should be shown to the checker.

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,"required":["flags"],
 "properties":{"flags":{"type":"array","maxItems":5,"items":{"type":"object","additionalProperties":false,
  "required":["type","segments","reason","requested_labels"],
  "properties":{"type":{"enum":["order_override_check","boundary_check","unmatched_check"]},
   "segments":{"type":"array","minItems":1,"maxItems":3,"items":{"type":"string"}},
   "reason":{"type":"string","maxLength":200},
   "requested_labels":{"type":"array","maxItems":8,"items":{"type":"string"}}}}}}}
```
