# staged_edge_screen: S4 edge screener (note-blind; plan 6.4)

Placeholders: `{{RULES}}`, `{{EDGE}}`, `{{LEFT_ID}}`, `{{LEFT}}`, `{{LEFT_EVENTS}}`, `{{RIGHT_ID}}`, `{{RIGHT}}`,
`{{RIGHT_EVENTS}}`, `{{NUMBERS}}`, `{{SCHEMA}}`. The view never says whether the edge is a current group boundary.

```text
{{RULES}}

TASK: Decide whether the activity CONTINUES across the cut between two consecutive clips, or whether a DIFFERENT intervention begins. You do not know the surgical plan and must not guess it. This is cut number {{EDGE}}.

BEFORE THE CUT (end of {{LEFT_ID}}):
{{LEFT}}
Verified events: {{LEFT_EVENTS}}

AFTER THE CUT (start of {{RIGHT_ID}}):
{{RIGHT}}
Verified events: {{RIGHT_EVENTS}}

CHANGE MEASUREMENTS AT THE CUT (percentile among all cuts in this video; support only, never decisive):
{{NUMBERS}}

Instructions:
- verdict:
  "same_target_same_activity" - the same structure is worked in the same way on both sides;
  "both_inactive_same_view" - no instrument on either side and the same view described;
  "completion_then_new_target" - an intervention reaches its end state before the cut and a different structure is approached after it;
  "activity_type_change" - the kind of action changes (for example contact -> displacement);
  "target_change" - the instrument works on a differently described structure;
  "instrument_presence_change" - instrument present on one side only;
  "instrument_exchange_only", "view_change_only", "bleeding_only" - only that changes;
  "change_inside_clip" - the real change happens inside a clip, not at this cut;
  "insufficient_evidence".
- left_state and right_state describe each side.
- same_target: true only if both sides cite lines describing the same structure.
- Cite at least one line per side.

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,
 "required":["edge","verdict","left_state","right_state","same_target","evidence","confidence"],
 "properties":{"edge":{"type":"integer"},
  "verdict":{"enum":["same_target_same_activity","both_inactive_same_view","completion_then_new_target","activity_type_change","target_change","instrument_presence_change","instrument_exchange_only","view_change_only","bleeding_only","change_inside_clip","insufficient_evidence"]},
  "left_state":{"enum":["completed","ongoing","inactive"]},
  "right_state":{"enum":["same_target","new_target","inactive"]},
  "same_target":{"type":"boolean"},
  "evidence":{"type":"array","minItems":2,"maxItems":6,"items":{"type":"object","additionalProperties":false,
    "required":["side","label","quote"],"properties":{"side":{"enum":["left","right"]},
     "label":{"type":"string"},"quote":{"type":"string","maxLength":200}}}},
  "confidence":{"enum":["low","medium","high"]}}}
```
