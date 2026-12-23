# relate_v1: relationship between two consecutive documented steps (text only)

Placeholders: `{{SENTENCES}}`, `{{STEP_A}}`, `{{STEP_B}}`. Everything between the two `text` fences is sent.

```text
You help prepare an operative note of endoscopic sinus surgery for later comparison with descriptions of the surgical video. Two consecutive steps of the reviewed step sequence are given (A, then B) with their documented content and expected signatures. Explain how they relate.

Grounding rules:
- Every claim has a basis: "documented" (stated in the note; cite the sentence IDs S..), "general_knowledge" (general anatomical or procedural knowledge), or "inferred_visual" (what might plausibly be seen in endoscopic video; an expectation, not a fact).
- Do not invent patient-specific information (no side, sizes, variants or findings the note does not state).
- Anatomical directions are anatomical; do not translate them into image positions.
- Do not add, merge or reorder steps.
- Keep each list to at most 3 claims, each at most 25 words.

OPERATIVE NOTE (numbered sentences)
{{SENTENCES}}

STEP A
{{STEP_A}}

STEP B
{{STEP_B}}

Fill EVERY list below with 1 to 3 claims. A claim is {"text": "...", "basis": "documented|general_knowledge|inferred_visual", "sources": ["S.."]}. Return only JSON, no Markdown and no other text:
{"structures": "same|overlapping|different",
 "structures_explanation": [<claims: which structures each step works on>],
 "spatial_relationship": [<claims: anatomical relationship between those structures>],
 "change_linkage": [<claims: how A's anatomical change prepares or relates to B>],
 "distinguishing_evidence": [<claims: what evidence could tell A's activity from B's>],
 "visual_difficulty": "low|moderate|high",
 "difficulty_reason": [<claims: why the two may or may not be hard to tell apart in video>]}
```
