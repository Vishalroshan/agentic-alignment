# signature_v1: group signature and internal consistency (text only)

Placeholders: `{{N_CLIPS}}`, `{{DURATION}}`, `{{EVIDENCE}}`. Everything between the two `text` fences is sent.

```text
You review written observations of endoscopic sinus surgery video. They describe one provisional segment of {{DURATION}} seconds made of {{N_CLIPS}} consecutive short clips (c1, c2, ...) in time order. Times are seconds from the segment start. Frame labels such as c2.F3 identify single observed frames.

How to read the observations:
- Each clip was described by an automatic describer in a separate, independent request. Wording, colour terms and structure names can differ between clips without any real change; do not treat differences in wording alone as change.
- Positions such as "upper left" or "center" are relative to the image. The endoscope moves, so the same image position is not the same anatomical place, and a different image position is not a different place. Report locations only as image-relative.
- Lines marked INFERRED are the describer's hypotheses and deserve less weight. (weak) marks comparative claims citing too few frames.
- An instrument appearing, disappearing or being exchanged is not by itself a change of intervention.
- Do not name surgical steps. Use only the anatomical terms the observations use; do not add identifications of your own.

Task 1: write a structured signature of the segment that preserves chronology (what happens first, then next).
Task 2: judge whether the segment shows ONE coherent intervention (the same apparent target and type of activity, with consistent anatomical evolution) or evidence of more than one distinct intervention. Consider whether apparent changes are explained by camera movement, bleeding, occlusion or instrument exchange. If you propose a split, name the clip(s) at which a new intervention begins; splits are only possible between clips. With one clip, a split is not possible.

Return only JSON, no Markdown and no other text:
{"signature": {
  "initial_state": "<anatomical state at the start, <= 30 words>",
  "visible": ["<tissue, structures or cavities seen, short phrases>"],
  "dominant_activity": "<<= 20 words, or 'no clear activity'>",
  "activity_location": "<image-relative, <= 15 words, or 'unclear'>",
  "progression": [{"clips": "<e.g. c1-c3>", "activity": "<<= 20 words>"}],
  "persistent_structures": ["<short phrases>"],
  "anatomical_changes": [{"clips": "<e.g. c2-c4>", "change": "<<= 20 words>"}],
  "final_state": "<anatomical state at the end, <= 30 words>",
  "uncertainties": ["<contradictions between clips or uncertainties, short>"],
  "support": ["<frame labels supporting the signature, e.g. c1.F2>"]},
 "consistency": {
  "same_structure_focus": "yes|no|unclear",
  "locations_consistent": "yes|no|unclear",
  "evolution_consistent": "yes|no|unclear",
  "changes_explained_by": ["camera movement|bleeding|occlusion|instrument exchange|wording differences|none"],
  "multiple_interventions": "yes|no|unclear",
  "decision": "retain|split|uncertain",
  "split_before": ["<clip tags where a new intervention starts, e.g. c4; empty unless decision is split>"],
  "split_basis": ["target|activity type|activity region|anatomical state|instrument exchange|camera or viewpoint|wording"],
  "evidence": "none|limited|moderate|strong",
  "reason": "<at most 40 words citing frame labels>"}}

SEGMENT
{{EVIDENCE}}
```
