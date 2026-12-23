# staged_claim_challenge: S3 claim challenger (note-blind; plan 6.3)

Placeholders: `{{RULES}}`, `{{CLIP}}`, `{{EVENTS}}`, `{{SCHEMA}}`. `{{EVENTS}}` lists only the modification events,
numbered from 0.

```text
{{RULES}}

TASK: Act as a sceptical reviewer. Another reader claimed the events below for one clip. For each event, decide whether the cited lines really show it.

CLIP:
{{CLIP}}

CLAIMED EVENTS:
{{EVENTS}}

For each event:
- "upheld": the cited lines state this change directly.
- "downgraded": the lines are compatible, but the change is only apparent, or an uncertainty line offers a non-intervention explanation (cite it).
- "rejected": the cited lines do not state this change, or the event rests only on (weak) lines, or the change is better explained by camera movement, bleeding, occlusion or an instrument exchange.
Do not add new events.

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,"required":["clip_id","verdicts"],
 "properties":{"clip_id":{"type":"string"},
  "verdicts":{"type":"array","items":{"type":"object","additionalProperties":false,
   "required":["event_index","status","reason","counter_labels"],
   "properties":{"event_index":{"type":"integer","minimum":0},
    "status":{"enum":["upheld","downgraded","rejected"]},
    "reason":{"enum":["stated_directly","apparent_only","alternative_explanation_stated","not_in_cited_lines","weak_only","instrument_exchange_only","camera_or_view_only","bleeding_only"]},
    "counter_labels":{"type":"array","maxItems":3,"items":{"type":"string"}}}}}}}
```
