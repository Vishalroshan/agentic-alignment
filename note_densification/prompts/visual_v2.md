# visual_v2: expected visual hypotheses for one step (targeted regeneration)

Used by `note_densification.v2` only for steps left with no visual hypothesis after the V1 claim review.
The model sees only the step's own verbatim passages and its documented (layer A) claims: no other step,
no general anatomy. Output is checked by the same rules as every V2 claim (verbatim `if`, no anatomy
outside the passages, verbatim instrument names, no sides or image positions).

```text
You write expected visual hypotheses for one step of an endoscopic sinus operation. They will later be compared with video. Use ONLY the documented passages and facts below.

Step {{STEP_ID}}: {{STEP_NAME}}
Documented passages (verbatim from the operative note):
{{PASSAGES}}
Documented facts:
{{FACTS}}

Rules:
- Each hypothesis is conditional on one documented passage: "if" must be copied word for word from the passages above.
- Name only structures and instruments that appear in the passages. Do not add other anatomy, tissue types (such as bone or mucosa), or anything other steps do.
- Do not use left or right, and do not use image positions (top, bottom, screen, clock). Anatomical directions in the note are not image directions.
- Describe what may be visible: an instrument in use, a change in tissue, an opening appearing, a structure moving.
- Give 1 to 3 hypotheses, each at most 25 words.

Return only JSON:
{"visual_hypotheses": [{"if": "<verbatim excerpt of a passage>", "expect": "<what may be visible>"}]}
```
