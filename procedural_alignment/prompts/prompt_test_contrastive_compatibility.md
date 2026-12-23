# prompt_test_contrastive_compatibility: method C of the V3 prompt experiment (contrastive pairwise)

Same evidence and anonymised options as `staged_pairwise_comparison.md` (method B). Instead of listing support for each option, the
model first separates what both options expect (shared, which cannot decide) from what only one option expects
(distinguishing), then checks each distinguishing change against the evidence with a citation. The reply ends with the
winner; insufficient evidence is answered with "neither" or "tie".

```text
{{RULES}}

TASK: Two documented surgical actions are candidates for ONE video segment. Decide which one the observations support better, using only what tells the two actions apart. You are not told the order of the actions and must not guess it. Do not use the names of anatomy or instruments; judge only the kind of visible change.

SEGMENT ({{DURATION}} s, {{N_CLIPS}} clips, instrument visible in {{INSTRUMENT_SHARE}} of frames):
Verified events:
{{EVENTS}}
Selected lines:
{{LINES}}
Neighbouring segments (context only): before: {{PREV}}; after: {{NEXT}}

OPTION 1: {{OPTION_1}}
OPTION 2: {{OPTION_2}}

Instructions:
1. shared: up to 3 visible changes that BOTH options expect. These cannot decide between them.
2. distinguishing: up to 3 visible changes per option that this option expects and the other option does not. Take them from the option texts only.
3. Check every distinguishing change against the evidence. status "observed": cite one printed label and copy a quote from that same line. "contradicted": cite the observed line that conflicts with it. "not_observed": label and quote are empty strings. Instrument contact, camera movement, bleeding, or an instrument appearing or leaving is not, by itself, a distinguishing change.
4. winner: "1" or "2" if only that option has an observed distinguishing change; "tie" if both have one; "neither" if no distinguishing change is observed. Never choose a winner from shared changes.
5. Reply with one JSON object on a single line, keys in this order: shared, distinguishing, confidence, winner. Always end with winner.

SCHEMA:
{{SCHEMA}}
```

```json
{"type":"object","additionalProperties":false,"required":["shared","distinguishing","confidence","winner"],
 "properties":{
  "shared":{"type":"array","maxItems":3,"items":{"type":"string","maxLength":120}},
  "distinguishing":{"type":"array","maxItems":6,"items":{"type":"object","additionalProperties":false,
    "required":["option","change","status","label","quote"],
    "properties":{"option":{"enum":["1","2"]},"change":{"type":"string","maxLength":120},
     "status":{"enum":["observed","not_observed","contradicted"]},
     "label":{"type":"string"},"quote":{"type":"string","maxLength":200}}}},
  "confidence":{"enum":["low","medium","high"]},
  "winner":{"enum":["1","2","tie","neither"]}}}
```
