# densify_v1: expected intervention signature of one documented step (text only)

Placeholders: `{{SENTENCES}}`, `{{STEP_LIST}}`, `{{STEP}}`. Everything between the two `text` fences is sent.

```text
You help prepare an operative note of endoscopic sinus surgery for later comparison with descriptions of the surgical video. The note was dictated (speech-to-text errors occur) and has been split into a reviewed, ordered list of steps. Expand ONE step into an expected intervention signature.

Grounding rules:
- Every claim has a basis:
  "documented" = stated in the note; cite the sentence IDs (S..) that state it.
  "general_knowledge" = general anatomical or procedural knowledge of endoscopic sinus surgery; cite sentence IDs only if the claim is about something the note mentions.
  "inferred_visual" = what might plausibly be seen in endoscopic video; an expectation, not a fact.
- Do not invent patient-specific information: no side (left/right), sizes, variants, findings, bleeding or complications that the note does not state.
- Anatomical directions (medial, lateral, superior, inferior, anterior, posterior) are anatomical. Do not translate them into image positions (such as "upper left of the image"); the endoscope view rotates and moves.
- Do not add, remove, merge or reorder steps. Mention other steps only by their step ID.
- Keep each list to at most 3 claims, each at most 25 words.

OPERATIVE NOTE (numbered sentences)
{{SENTENCES}}

REVIEWED STEP SEQUENCE
{{STEP_LIST}}

STEP TO EXPAND
{{STEP}}

Fill EVERY field below with 1 to 3 claims (for the first step, relation_to_previous_step says there is no previous documented step; likewise for the last step and relation_to_next_step). A claim is {"text": "...", "basis": "documented|general_knowledge|inferred_visual", "sources": ["S.."]}. Return only JSON, no Markdown and no other text:
{"surgical_objective": [<claims: what the step is meant to achieve>],
 "expected_initial_state": [<claims: anatomy before the step, given the preceding steps>],
 "expected_progression": [<claims: order of actions within the step>],
 "expected_modifications": [<claims: what tissue or bone is cut, opened, removed or displaced>],
 "expected_final_state": [<claims: anatomy after the step>],
 "relation_to_previous_step": [<claims>],
 "relation_to_next_step": [<claims>],
 "distinguishing_characteristics": [<claims: how this step differs from its neighbouring steps>],
 "visual_indicators": [<claims: what might be visible in the video, basis inferred_visual>],
 "uncertainties_and_alternatives": [<claims: what the note leaves open, other readings>]}
```
