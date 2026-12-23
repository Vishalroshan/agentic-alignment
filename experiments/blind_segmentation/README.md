# Blind segmentation (experiment)

- **Purpose:** Test whether a coding agent (Claude) segments a surgery from evidence files alone, with case names
  replaced by aliases. Three evidence levels: `A0_numerical` (numerical grouping only), `A1_semantic` (+ semantic
  refinement), `A2_note_guided` (+ operative-note steps).
- **Inputs:** stage outputs of a case (allowlisted files only; never annotations or evaluations).
- **Outputs:** isolated workspaces (agent side) and an admin folder with the alias map (kept apart); after the agent
  has written its predictions, evaluation and review videos under `outputs/<case>/evaluation/blind_v1/`.
- **Status:** experiment; stopped after the first case.

```bash
python experiments/blind_segmentation/export_blind_workspaces.py --cases case_a case_b \
    --out agentic_segmentation_blind --admin agentic_segmentation_blind_admin
# the agent works inside one workspace and writes predictions/; then, admin side:
python experiments/blind_segmentation/evaluate_blind.py case_B A1_semantic A2_note_guided
python experiments/blind_segmentation/render_blind_review.py case_B A1_semantic A2_note_guided
```

`render_blind_note_steps.py` and `render_blind_note_steps_clean.py` draw single-configuration review videos for a
note-guided run. The evaluation and render scripts take positional arguments (alias, configurations) and read the
alias map from `agentic_segmentation_blind_admin/alias_map.json` in the working directory.
