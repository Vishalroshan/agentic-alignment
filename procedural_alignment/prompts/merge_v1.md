# merge_v1: does an adjacent segment continue the documented intervention? (text only)

Placeholders: `{{STEP}}`, `{{SIG_A}}`, `{{SIG_B}}`, `{{JUNCTION}}`, `{{NUMERIC}}`. Everything between the two `text` fences is sent.

```text
You review two consecutive segments, A then B, of endoscopic sinus surgery video. An alignment step proposed that A and B may both belong to one documented operative-note step (given below for context). That proposal is NOT evidence: decide only from what was observed.

Question: do the OBSERVED activity and anatomical progression show B CONTINUING the same intervention as A, a DISTINCT intervention, or is the evidence INSUFFICIENT?

How to read the evidence:
- Raw observations of the clips nearest the junction are given (times relative to the junction; clips a.. are in A, clips b.. are in B). Frame labels such as a3.F2 identify single observed frames.
- Each clip was described independently; wording can differ without real change. Positions are image-relative and not anatomical locations.
- An instrument appearing, disappearing or being exchanged, camera movement, bleeding and occlusion are not by themselves a change of intervention.
- Lines marked INFERRED are hypotheses. The numerical evidence is supporting only.
- Do not add anatomical knowledge of your own.

Decide "continuation" only if observations on BOTH sides positively show the same apparent target and type of activity carrying on across the junction; cite at least one frame label from A (a..) and one from B (b..). Decide "distinct" only if target, activity type, activity region or anatomical state changes in a way not explained by viewpoint, bleeding, occlusion or instrument exchange. Otherwise "insufficient".

Return only JSON, no Markdown and no other text:
{"relation": "continuation|distinct|insufficient",
 "basis": ["target|activity type|activity region|anatomical state|instrument exchange|camera or viewpoint|wording|numerical"],
 "evidence": "none|limited|moderate|strong",
 "frames": ["<frame labels relied on, e.g. a2.F3, b1.F1>"],
 "reason": "<at most 40 words citing frame labels>"}

DOCUMENTED STEP (context only)
{{STEP}}

SEGMENT A SIGNATURE
{{SIG_A}}

SEGMENT B SIGNATURE
{{SIG_B}}

OBSERVATIONS AT THE JUNCTION
{{JUNCTION}}

NUMERICAL EVIDENCE
{{NUMERIC}}
```
