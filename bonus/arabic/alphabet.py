"""Official 28 isolated Arabic letters and their Classical CV family/dot taxonomy."""

ARABIC_28 = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
ARABIC_SET = frozenset(ARABIC_28)

# (family, expected_dot_count, expected_dot_position)
# dot_position in {"none", "above", "below", "inside"}
# Note: ك (kaf) often carries a detached small hamza-like mark inside/above the L-stroke.
# We model that explicitly in `classifier.py` rather than confusing it with a dot of ذ/خ.
LETTER_INFO = {
    "ا": ("alef", 0, "none"),
    "ب": ("baa",  1, "below"),
    "ت": ("baa",  2, "above"),
    "ث": ("baa",  3, "above"),
    "ج": ("jeem", 1, "below"),   # dot sits inside/below upper roof curve
    "ح": ("jeem", 0, "none"),
    "خ": ("jeem", 1, "above"),
    "د": ("dal",  0, "none"),
    "ذ": ("dal",  1, "above"),
    "ر": ("raa",  0, "none"),
    "ز": ("raa",  1, "above"),
    "س": ("seen", 0, "none"),
    "ش": ("seen", 3, "above"),
    "ص": ("sad",  0, "none"),
    "ض": ("sad",  1, "above"),
    "ط": ("taa",  0, "none"),
    "ظ": ("taa",  1, "above"),
    "ع": ("ain",  0, "none"),
    "غ": ("ain",  1, "above"),
    "ف": ("faa",  1, "above"),
    "ق": ("faa",  2, "above"),
    "ك": ("kaf",  0, "none"),
    "ل": ("lam",  0, "none"),
    "م": ("meem", 0, "none"),
    "ن": ("noon", 1, "above"),   # separated visually by deeper bowl vs ب/ت/ث; grouped carefully in reports
    "ه": ("haa",  0, "none"),
    "و": ("waw",  0, "none"),
    "ي": ("yaa",  2, "below"),   # distinct S-hook body + 2 dots below
}

# Logical dot-family groupings matching the university project specification
SPEC_FAMILIES = {
    "baa_group":  ("ب", "ت", "ث", "ن", "ي"),
    "jeem_group": ("ج", "ح", "خ"),
    "dal_group":  ("د", "ذ"),
    "raa_group":  ("ر", "ز"),
    "seen_group": ("س", "ش"),
    "sad_group":  ("ص", "ض"),
    "taa_group":  ("ط", "ظ"),
    "ain_group":  ("ع", "غ"),
    "faa_group":  ("ف", "ق"),
}

FAMILY_MEMBERS = {}
for _ch, (_fam, _dc, _dp) in LETTER_INFO.items():
    FAMILY_MEMBERS.setdefault(_fam, []).append(_ch)

FAMILIES = tuple(FAMILY_MEMBERS.keys())
assert len(ARABIC_28) == 28 and len(LETTER_INFO) == 28
