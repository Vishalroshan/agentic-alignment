# boundary_v1: does the intervention change at a candidate time? (text only)

Placeholders: `{{WINDOWS}}`. Everything between the two `text` fences is sent.

```text
You review written observations of endoscopic sinus surgery video around candidate time points. For each candidate you receive the observations from 16 seconds before to 16 seconds after it. Times are seconds relative to the candidate (negative = before, positive = after). Candidates are given in random order with arbitrary IDs.

Question: do the observations support CONTINUATION of the same surgical intervention across the candidate time, or a MEANINGFUL CHANGE in the intervention?

Consider:
- whether the apparent target of the instrument interaction changes;
- whether the dominant region of activity changes;
- whether the type of intervention changes (e.g. contact, cutting, removal, suction);
- whether an earlier anatomical modification appears completed and persists while activity moves elsewhere;
- whether the same local activity simply continues;
- alternative explanations for apparent change: viewpoint or camera movement, bleeding, occlusion, instrument exchange or withdrawal.

Do not identify anatomical structures by name and do not name surgical steps. Do not assume changes occur at any particular rate; similar scores for many candidates are acceptable.

Score:
0 = strong evidence of continued intervention
1 = some evidence of continued intervention
2 = ambiguous or insufficient evidence
3 = evidence of a meaningful intervention change
4 = strong and specific evidence of intervention change

Insufficient evidence is 2 with evidence "none" or "limited"; it is not evidence of continuation. Use 0-1 only when the observations positively show the same activity continuing across the candidate time.

The sections OBSERVED are descriptions; the sections INFERRED are an automatic describer's hypotheses and deserve less weight. (weak) marks comparative claims citing too few frames.

Return only JSON, no Markdown and no other text:
{"results": [{"id": "<candidate id>", "change": <integer 0-4>, "evidence": "none|limited|moderate|strong", "support": "<at most 25 words citing the observations>", "alternative": "<at most 15 words: most plausible alternative explanation, or none>"}]}
Return exactly one result per candidate, using the given IDs.

CANDIDATES
{{WINDOWS}}
```
