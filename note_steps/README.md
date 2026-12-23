# Note steps (stage 8a)

- **Purpose:** Ordered list of surgical steps extracted from the operative note by Qwen, then reviewed.
- **Inputs:** the operative-note PDF
- **Outputs:** `outputs/<case>/note_steps/<run>/steps_reviewed.json`
- **Usage:** `aa-note-steps --cases case_a`
- **Status:** run on real cases (v1; v2 = `extract_v2`)

## Details

Future standalone project that extracts a chronologically ordered list of surgical steps from each dictated operative-note PDF. Each step carries its anatomical target, actions, instruments, spatial details, expected anatomical change, video observability and supporting source passages.

Inference is text only. It uses the Qwen3.5-9B checkpoint, quantization (INT8 language model) and runner of `qwen_descriptions` (`qwen_descriptions.observe.load_model`):
- greedy decoding, thinking off, `max_new_tokens` of 8192;
- one note per request, with the model loaded once per process.

Not used: video, visual observations, candidate boundaries or ground-truth annotations.

```bash
conda activate vlm_qwen35
python -m pip install pymupdf && python -m pip install --no-deps -e ./note_steps   # once; qwen_descriptions is already installed there
aa-note-steps --cases case_e case_b case_a   # prints each note's ordered steps for review
```

**Text.** PDF text is extracted with PyMuPDF (`page.get_text()`, pages joined by a newline) and saved unchanged as `note.txt`. PDFs are never converted to images.

**Prompt.** `prompts/extract_v1.md`, as supplied. The note text replaces `{{OPERATIVE_NOTE_TEXT}}`.

**Duplicates.** Each note is compared with the notes of earlier cases (whitespace-normalized, case-insensitive). A note that is identical, or at least 0.9 similar, to an earlier note is recorded as `duplicate` and not sent to the model.

**Validation.** These count as errors, and a note is `ok` only if there are none:
- invalid JSON;
- missing keys;
- step IDs that are not consecutive from 1;
- a step without source text;
- a source passage that does not occur in `note.txt` after whitespace normalization;
- truncation at `max_new_tokens`.

These count as warnings:
- a passage found only when case is ignored, or only as fragments around an ellipsis;
- a `video_observability` outside likely, uncertain or unlikely;
- non-numeric endoscope angles;
- list fields that are not lists.

**Outputs** (local, gitignored) in `outputs/<case>/note_steps/v1/`:
- **`note.txt`:** the extracted text.
- **`steps.json`:** holds:
  - status;
  - `steps`, `excluded_preparation` and `global_uncertainties`;
  - validation: JSON mode, errors, warnings, and every source passage with where it was found;
  - the raw response;
  - inference statistics;
  - model settings, prompt and note hashes.
- **`manifest.json`:** holds the source PDF and its hash, the extraction library, note hash, duplicate check, prompt version/hash, model settings and status.

A note is skipped on the next run when its prompt, model settings and note text are unchanged. `--retry-failed` reruns notes that are not `ok`. Tests: `python -m pytest -q note_steps/tests`.
