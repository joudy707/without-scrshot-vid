"""UTF-8 and UTF-8 BOM Arabic word-list loader preserving logical Unicode order."""
import re

from .alphabet import ARABIC_SET

# Arabic diacritics (tashkeel) and tatweel (kashida)
_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u0640\u064B-\u065F\u0670\u06D6-\u06ED]")

# Optional explicit variant normalization (OFF by default to preserve the official 28-letter alphabet)
_VARIANT_MAP = str.maketrans({
    "\u0622": "\u0627",  # آ -> ا
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
    "\u0629": "\u0647",  # ة -> ه
    "\u0649": "\u064A",  # ى -> ي
})


def normalize_arabic_text(text, strip_diacritics=True, normalize_variants=False):
    """Clean whitespace/diacritics while NEVER reversing logical Unicode order."""
    s = text.strip()
    if strip_diacritics:
        s = _DIACRITICS_RE.sub("", s)
    if normalize_variants:
        s = s.translate(_VARIANT_MAP)
    return s


def load_arabic_words(path, strip_diacritics=True, normalize_variants=False, strict=False):
    """Load target words from a UTF-8 or UTF-8 BOM text file (one word per line).

    Preserves exact logical Unicode character ordering (index 0 = first letter of the word,
    which appears rightmost when written horizontally right-to-left).
    """
    if not path:
        return []
    words = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, raw in enumerate(f, start=1):
            w = normalize_arabic_text(raw, strip_diacritics=strip_diacritics,
                                      normalize_variants=normalize_variants)
            if not w or w.startswith("#"):
                continue
            if strict:
                bad = [ch for ch in w if ch not in ARABIC_SET]
                if bad:
                    raise ValueError(
                        f"Line {line_no}: word '{w}' contains character(s) outside the 28-letter Arabic alphabet: {bad}"
                    )
            words.append(w)
    return words
