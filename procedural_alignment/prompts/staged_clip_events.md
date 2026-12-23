# staged_clip_events: S2 clip reader (note-blind; plan 6.2)

Placeholders: `{{RULES}}`, `{{EVENT_VOCABULARY}}`, `{{PREV}}`, `{{NEXT}}`, `{{CLIP}}`, `{{SCHEMA}}`.

```text
{{RULES}}

TASK: List what happens in ONE clip, as typed events. You are not told anything about the surgery plan.

CONTEXT (read-only, do not describe):
{{PREV}}
{{NEXT}}

CLIP:
{{CLIP}}

Instructions:
- instrument_state: "absent_all", "present_some" or "present_all", from the instrument fields.
- events: each visible event, typed with one of: {{EVENT_VOCABULARY}}. Cite the frames or lines that show it and copy a quote. basis = "frame" if a frame line shows it, else the tag of the claim line ("clear", "apparent", "weak").
- A change you can explain by camera movement, bleeding or an instrument exchange must be typed "view_change", "bleeding_change" or "instrument_exchange", not as a modification.
- target_descriptor: copy the words that name what the instrument works on (for example "pale curved bony surface"). Use "" if no instrument.
- episode: "starts" if the work on this target begins in this clip, "continues" if it was already under way in the previous frame, "completes" if an end state is reached (the structure is gone, displaced or opened, or the instrument withdraws after the change), "none" if no instrument.
- caveats: uncertainty lines (cite them) that offer a non-intervention explanation.

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,
 "required":["clip_id","instrument_state","events","episode","caveats"],
 "properties":{
  "clip_id":{"type":"string","pattern":"^clip_[0-9]{3}$"},
  "instrument_state":{"enum":["absent_all","present_some","present_all"]},
  "events":{"type":"array","maxItems":8,"items":{"type":"object","additionalProperties":false,
    "required":["type","labels","quote","basis","target_descriptor"],
    "properties":{
      "type":{"enum":["opening_appears","opening_enlarged","entry_into_opening","separation","displacement","progressive_reduction","fragmentation","grasp_or_removal","no_instrument_view","contact_only","bleeding_change","withdrawal","instrument_exchange","view_change"]},
      "labels":{"type":"array","minItems":1,"maxItems":6,"items":{"type":"string","pattern":"^clip_[0-9]{3}\\.(F|L)[0-9]+$"}},
      "quote":{"type":"string","maxLength":200},
      "basis":{"enum":["frame","clear","apparent","weak"]},
      "target_descriptor":{"type":"string","maxLength":80}}}},
  "episode":{"type":"object","additionalProperties":false,"required":["status","target_descriptor","labels"],
    "properties":{"status":{"enum":["starts","continues","completes","none"]},
      "target_descriptor":{"type":"string","maxLength":80},
      "labels":{"type":"array","maxItems":4,"items":{"type":"string"}}}},
  "caveats":{"type":"array","maxItems":4,"items":{"type":"object","additionalProperties":false,
    "required":["label","explanation"],"properties":{"label":{"type":"string"},
      "explanation":{"enum":["camera_movement","bleeding","occlusion","instrument_exchange","out_of_view","unknown"]}}}}}}
```
