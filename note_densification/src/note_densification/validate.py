"""Note sentences and validation of densified claims. Pure Python; no model."""
import re

BASES = ("documented", "general_knowledge", "inferred_visual")
STEP_FIELDS = ("surgical_objective", "expected_initial_state", "expected_progression", "expected_modifications",
               "expected_final_state", "relation_to_previous_step", "relation_to_next_step",
               "distinguishing_characteristics", "visual_indicators", "uncertainties_and_alternatives")
PAIR_FIELDS = ("structures_explanation", "spatial_relationship", "change_linkage", "distinguishing_evidence",
               "difficulty_reason")
PAIR_ENUMS = {"structures": ("same", "overlapping", "different"), "visual_difficulty": ("low", "moderate", "high")}
MAX_CLAIMS = 3
MAX_WORDS = 25
SIDE = re.compile(r"\b(left|right)\b", re.I)
IMAGE_POS = re.compile(r"\b(image|screen|frame|field of view|of the view|clock|top|bottom|upper[- ]left|upper[- ]right|"
                       r"lower[- ]left|lower[- ]right)\b", re.I)
WORD = re.compile(r"[a-z]{5,}")


def norm(s):
    return " ".join(s.split())


def sentences(note):
    """[(S1, text), ...]: whitespace-normalised note split after '.', '?' or '!'."""
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", norm(note)) if p.strip()]
    return [(f"S{i}", p) for i, p in enumerate(parts, 1)]


def source_sentences(passages, sents):
    """Sentence IDs containing (or contained in) each source passage, case-insensitive."""
    out = []
    for p in passages:
        p = norm(p).lower().rstrip(".")
        ids = [sid for sid, s in sents if p in s.lower() or s.lower().rstrip(".") in p]
        out.append(ids)
    return out


def check_claims(obj, fields, sents, note_has_side, own=None):
    """(errors, warnings). own: sentence IDs a documented claim is expected to cite (warning if outside)."""
    errors, warnings = [], []
    text = dict(sents)
    if not isinstance(obj, dict):
        return ["response is not a JSON object"], []
    for f in fields:
        claims = obj.get(f)
        if not isinstance(claims, list):
            errors.append(f"{f}: missing or not a list")
            continue
        if not claims:
            errors.append(f"{f}: empty")
        if len(claims) > MAX_CLAIMS:
            warnings.append(f"{f}: {len(claims)} claims (> {MAX_CLAIMS})")
        for k, c in enumerate(claims):
            where = f"{f}[{k}]"
            if not isinstance(c, dict) or not isinstance(c.get("text"), str) or not c["text"].strip():
                errors.append(f"{where}: claim without text")
                continue
            if c.get("basis") not in BASES:
                errors.append(f"{where}: basis {c.get('basis')!r} not in {list(BASES)}")
            src = c.get("sources") or []
            if not isinstance(src, list):
                errors.append(f"{where}: sources not a list")
                src = []
            bad = [s for s in src if s not in text]
            if bad:
                errors.append(f"{where}: unknown sentence IDs {bad}")
            good = [s for s in src if s in text]
            if c.get("basis") == "documented":
                if not good:
                    errors.append(f"{where}: documented claim cites no note sentence")
                else:
                    if own is not None and not set(good) & own:
                        warnings.append(f"{where}: documented claim cites only sentences outside this step ({good})")
                    cited = " ".join(text[s] for s in good).lower()
                    if not set(WORD.findall(c["text"].lower())) & set(WORD.findall(cited)):
                        warnings.append(f"{where}: documented claim shares no content word with its cited sentences")
            if len(c["text"].split()) > MAX_WORDS:
                warnings.append(f"{where}: {len(c['text'].split())} words (> {MAX_WORDS})")
            if not note_has_side and SIDE.search(c["text"]):
                warnings.append(f"{where}: mentions a side (left/right) that the note does not state: {c['text']!r}")
            if IMAGE_POS.search(c["text"]):
                warnings.append(f"{where}: possible image-relative position: {c['text']!r}")
            if f == "visual_indicators" and c.get("basis") == "documented":
                warnings.append(f"{where}: visual indicator marked documented")
    return errors, warnings


def check_pair(obj, sents, note_has_side):
    errors, warnings = check_claims(obj, PAIR_FIELDS, sents, note_has_side)
    if isinstance(obj, dict):
        for k, allowed in PAIR_ENUMS.items():
            if obj.get(k) not in allowed:
                errors.append(f"{k}: {obj.get(k)!r} not in {list(allowed)}")
    return errors, warnings
