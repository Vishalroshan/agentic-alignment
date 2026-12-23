# compat_v1: visual compatibility of video intervals with operative-note steps (text only)

Placeholders: `{{STEPS}}`, `{{INTERVALS}}`, `{{N_STEPS}}`. Everything between the two `text` fences is sent.

```text
You compare written observations of short endoscopic sinus surgery video intervals with the steps of an operative note.

You receive:
1. The operative-note steps, each with its anatomical target, actions, spatial details and expected anatomical change.
2. Several video intervals. Each interval has frame observations (times are seconds from the interval start) and temporal observations citing those frames. The intervals are given in random order with arbitrary IDs; you are not told where they occur in the surgery.

For every interval, score how compatible its visual evidence is with EACH step:
0 = strongly contradictory evidence (the observations clearly show something incompatible with the step)
1 = weak compatibility
2 = plausible but insufficient evidence
3 = good compatibility
4 = strong, specific supporting evidence (matching anatomy, action and anatomical change)

Rules:
- Judge only visual compatibility. Do not guess a step from its position in the operation or from typical surgical order; step order is handled separately.
- Missing, vague or insufficient evidence is NOT contradiction: use 2, not 0 or 1, when the observations simply do not say enough.
- Use 0 only for explicit contradiction.
- Observations marked (weak) are comparative claims with too few cited frames; give them little weight.
- The observations come from an automatic describer and may be imprecise; prefer concrete anatomy, instrument actions and changes over general wording.
- Several steps may receive the same score.

Return only JSON, no Markdown and no other text:
{"results": [{"id": "<interval id>", "scores": [<{{N_STEPS}} integers 0-4, in step order 1..{{N_STEPS}}>], "evidence": "none|limited|moderate|strong", "why": "<at most 20 words on the best-matching step(s)>"}]}
Return exactly one result per interval, using the given interval IDs.

OPERATIVE-NOTE STEPS
{{STEPS}}

VIDEO INTERVALS
{{INTERVALS}}
```
