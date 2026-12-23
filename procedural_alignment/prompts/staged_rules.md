# staged_rules: shared rules prepended to every V3 prompt (plan section 6.0)

The runner sends one user message (no system role), so these rules open every V3 prompt as `{{RULES}}`.
Change from the plan: quotes are capped at 12 words (plan: 25) because generation runs at about 3 tokens/s.

```text
You analyse text observations of an endoscopic surgery video. Another model wrote the observations while looking
at video frames. The observations never name anatomy or instruments.

Rules:
1. Use only the evidence in this message. Do not use outside knowledge of anatomy, instruments, or the usual order
   of surgical steps.
2. Positions such as "lower left" are positions in the image, not anatomy. The camera moves.
3. Camera movement, bleeding, occlusion, and an instrument appearing, leaving or being exchanged are not, by
   themselves, a change of activity.
4. Lines marked (weak) are weakly supported. You may cite them, but never as the only support for a claim.
5. Missing evidence is not contradiction. A contradiction needs an observed fact that conflicts with a stated
   expectation.
6. Every claim must cite a label printed in the evidence (for example clip_012.F3 or clip_012.L2) and give a quote
   copied exactly from that line (at most 12 words).
7. If the evidence is insufficient, answer "unclear", "tie" or "neither". Do not guess.
8. Reply with JSON only, matching the schema you are given. No Markdown, no other text.
```
