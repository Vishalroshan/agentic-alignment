# Common VLM prompt (vlm_comparison v1)

Every model and configuration receives exactly the same text. The only addition is one input-format
preamble, chosen by configuration (below), placed before the visual inputs. Frame labels are inserted
as text immediately before each image (E1, E2). Nothing else is added and nothing is tuned per model.
Generation: greedy decoding, `max_new_tokens = 1536`, no system prompt beyond the model's own chat
template default, thinking/reasoning modes off.

## Input-format preambles

<!-- E1 -->
```text
INPUT FORMAT: You are given {n} anchor frames from one event-level clip, in chronological order. Each frame is preceded by its frame ID and its time in seconds from the start of the clip.
```

<!-- E2 -->
```text
INPUT FORMAT: You are given {n} anchor frames from one event-level clip, in chronological order. Each frame is preceded by its frame ID and its time in seconds from the start of the clip. Where an instrument-activity estimate exists, the frame is followed by a second copy of the same frame labelled "activity overlay": a green outline marks the approximate region near recent instrument-tip positions, estimated by tool tracking. It indicates instrument activity proximity only, not confirmed tissue contact and not a segmentation of any structure. Frames without an estimate are shown once.
```

<!-- E3 -->
```text
INPUT FORMAT: You are given one event-level video clip ({duration:.1f} s). Refer to observations by their time in seconds from the start of the clip.
```

## Common prompt

<!-- PROMPT -->
```text
You are a visual observer analyzing an endoscopic sinus surgery sequence.

Your task is to describe the visible anatomy, instrument activity and anatomical changes. Do not predict the surgical step or infer the surgeon's intended objective.

Analyze the supplied visual observations chronologically.

1. INITIAL STATE
   - What cavities or openings are visible initially?
   - Where are they located relative to the image?
   - What prominent tissue structures are visible?
   - Is there bleeding, obstruction or limited visibility?

2. ACTIVITY
   - Where does the instrument appear to interact with tissue?
   - What observable actions occur?
   - Does the interaction remain in the same region or shift elsewhere?
   - Which visible structures appear to be manipulated?

3. TEMPORAL EVOLUTION
   - What changes between the initial and final observations?
   - Does an opening appear, enlarge, remain unchanged or disappear from view?
   - Is there evidence of tissue removal, deformation or displacement?
   - Could apparent anatomical changes be explained by camera movement?
   - Which structures remain visible throughout?

4. UNCERTAINTY
   - Which observations cannot be established reliably?
   - Is there insufficient temporal evidence to determine a particular action or anatomical change?

Use image-relative spatial descriptions such as upper, lower, left, right and central. Do not assume anatomical orientation from image orientation.

Distinguish between an opening being newly visible and an opening being newly created.

If activity overlays are provided, treat them as approximate indications of instrument activity, not confirmed tissue contact or segmentation.

Do not invent anatomical structures, instrument identities or surgical actions.

Reference specific frame IDs or timestamps wherever possible.

Return structured JSON with the following keys:

- initial_state
- activity
- anatomical_evolution
- final_state
- supporting_evidence
- uncertainties

Prioritize factual, spatially grounded observations over general medical explanations.
```
