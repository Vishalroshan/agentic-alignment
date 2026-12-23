# compare_v1: adjacent group continuation vs distinct intervention (text only)

Placeholders: `{{SIG_A}}`, `{{SIG_B}}`, `{{JUNCTION}}`, `{{NUMERIC}}`. Everything between the two `text` fences is sent.

```text
You review two consecutive provisional segments, A then B, of endoscopic sinus surgery video. You receive a structured signature of each segment (written earlier from the observations), the raw observations of the clips nearest the junction between them (times in seconds relative to the junction; clips a.. are in A, clips b.. are in B), and numerical evidence.

Question: does B CONTINUE the same surgical intervention as A, is it a DISTINCT intervention, or is the evidence INSUFFICIENT to decide?

How to read the evidence:
- Each clip was described in a separate, independent request. Wording, colour terms and structure names can differ between clips without any real change.
- Positions such as "upper left" are relative to the image; the endoscope moves, so image positions are not registered anatomical locations.
- An instrument appearing, disappearing or being exchanged is not by itself a change of intervention. Camera movement, bleeding and occlusion can make the view change without the intervention changing.
- The numerical evidence is supporting only: a high percentile means a larger change in image features than at most clip junctions of this video. It cannot by itself establish continuation or distinctness.
- Lines marked INFERRED are hypotheses and deserve less weight. Do not name surgical steps.

Decide "continuation" only if the observations positively show the same apparent target and type of activity carrying on across the junction. Decide "distinct" only if the target, activity type, activity region or anatomical state changes in a way not explained by viewpoint, bleeding, occlusion or instrument exchange. Otherwise decide "insufficient".

Return only JSON, no Markdown and no other text:
{"relation": "continuation|distinct|insufficient",
 "basis": ["target|activity type|activity region|anatomical state|instrument exchange|camera or viewpoint|wording|numerical"],
 "evidence": "none|limited|moderate|strong",
 "reason": "<at most 40 words citing frame labels>",
 "alternative": "<at most 15 words: the most plausible other reading, or none>"}

SEGMENT A SIGNATURE
{{SIG_A}}

SEGMENT B SIGNATURE
{{SIG_B}}

OBSERVATIONS AT THE JUNCTION
{{JUNCTION}}

NUMERICAL EVIDENCE
{{NUMERIC}}
```
