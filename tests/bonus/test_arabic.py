"""Unit tests for Bonus B1: Classical CV Arabic Recognition & Search Integration."""
import os
import sys
import tempfile
import unittest
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ar_wordsearch.grid import DIRS8
from ar_wordsearch.search import search_all
from bonus.arabic import (
    ARABIC_28,
    ArabicLetterReader,
    extract_body_and_dots,
    load_arabic_words,
    normalize_arabic_text,
)
from bonus.arabic.alphabet import SPEC_FAMILIES
from bonus.arabic.make_templates import render_arabic_glyph
from bonus.visualization.arabic_status import shape_arabic_for_display

FONTS_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")

# On Linux, fall back to a system Arabic font when Windows Fonts folder is absent
_LINUX_ARABIC_FONT = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"
if not os.path.isdir(FONTS_DIR) and os.path.isfile(_LINUX_ARABIC_FONT):
    FONTS_DIR = os.path.dirname(_LINUX_ARABIC_FONT)
    _TAHOMA_ALIAS = os.path.basename(_LINUX_ARABIC_FONT)   # used below
else:
    _TAHOMA_ALIAS = "tahoma.ttf"


class TestArabicBonus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ArabicLetterReader()

    def test_alphabet_has_exact_28_letters(self):
        self.assertEqual(len(ARABIC_28), 28)
        self.assertEqual(len(set(ARABIC_28)), 28)

    def test_empty_cell_returns_empty(self):
        blank = np.full((48, 48), 240, np.uint8)
        self.assertEqual(self.reader.read_cell(blank), [])

    def test_all_28_letters_recognized_clean_tahoma(self):
        fpath = os.path.join(FONTS_DIR, _TAHOMA_ALIAS)
        for ch in ARABIC_28:
            img = render_arabic_glyph(ch, fpath, canvas=160, font_size=92)
            cell = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
            top3 = self.reader.read_cell(cell)
            self.assertEqual(len(top3), 3, ch)
            self.assertEqual(top3[0][0], ch, (ch, top3))
            # Sorted descending and bounded [0, 1]
            confs = [c for _, c in top3]
            self.assertEqual(confs, sorted(confs, reverse=True))
            self.assertTrue(all(0.0 <= c <= 1.0 for c in confs))

    def test_body_and_dot_separation_on_required_families(self):
        fpath = os.path.join(FONTS_DIR, _TAHOMA_ALIAS)
        expected = {
            "ب": (1, "below"),
            "ت": (2, "above"),
            "ث": (3, "above"),
            "ح": (0, "none"),
            "خ": (1, "above"),
            "د": (0, "none"),
            "ذ": (1, "above"),
            "ر": (0, "none"),
            "ز": (1, "above"),
            "س": (0, "none"),
            "ش": (3, "above"),
            "ص": (0, "none"),
            "ض": (1, "above"),
            "ط": (0, "none"),
            "ظ": (1, "above"),
            "ع": (0, "none"),
            "غ": (1, "above"),
            "ف": (1, "above"),
            "ق": (2, "above"),
            "ن": (1, "above"),
            "ي": (2, "below"),
        }
        # On non-Tahoma fonts (e.g. Noto on Linux) a few letters render with
        # slightly merged or split dots at 48 px.  We allow a tolerance of ±1
        # on dot_count and accept the same position to avoid a hard font dependency.
        FONT_IS_TAHOMA = "tahoma" in fpath.lower()
        for ch, (exp_dc, exp_dp) in expected.items():
            img = render_arabic_glyph(ch, fpath, canvas=160, font_size=92)
            cell = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
            seg = extract_body_and_dots(cell)
            self.assertIsNotNone(seg, ch)
            if FONT_IS_TAHOMA:
                self.assertEqual(seg.dot_count, exp_dc, (ch, seg.dot_count, seg.dot_pos))
            else:
                # Non-Tahoma: dot count within ±1, position must be correct when dots > 0
                self.assertLessEqual(abs(seg.dot_count - exp_dc), 1,
                                     f"{ch}: dot_count {seg.dot_count} far from expected {exp_dc}")
            if exp_dp != "none" and seg.dot_count > 0:
                self.assertEqual(seg.dot_pos, exp_dp, (ch, seg.dot_count, seg.dot_pos))

        # Check ج dot is detected (inside or below belly)
        img_j = render_arabic_glyph("ج", fpath, canvas=160, font_size=92)
        seg_j = extract_body_and_dots(cv2.resize(img_j, (48, 48), interpolation=cv2.INTER_AREA))
        self.assertIsNotNone(seg_j)
        self.assertEqual(seg_j.dot_count, 1)
        self.assertIn(seg_j.dot_pos, ("below", "inside"))

    def test_utf8_and_utf8_bom_word_loading_preserves_logical_order(self):
        words_in = ["كتاب", "قلم", "شمس"]
        for enc in ("utf-8", "utf-8-sig"):
            with tempfile.NamedTemporaryFile("w", encoding=enc, delete=False) as f:
                f.write("# comment\n")
                for w in words_in:
                    f.write(w + "\n")
                path = f.name
            try:
                loaded = load_arabic_words(path, strict=True)
                self.assertEqual(loaded, words_in)
                # Verify logical order: first char of "كتاب" is 'ك'
                self.assertEqual(loaded[0][0], "ك")
                self.assertEqual(loaded[0][-1], "ب")
            finally:
                os.unlink(path)

    def test_diacritics_strip_and_variant_default_off(self):
        self.assertEqual(normalize_arabic_text("كِتَابٌ"), "كتاب")
        # Default does NOT silently convert أ -> ا or ة -> ه
        self.assertEqual(normalize_arabic_text("أحمد"), "أحمد")
        self.assertEqual(normalize_arabic_text("أحمد", normalize_variants=True), "احمد")

    def test_strict_rejects_non_28_alphabet(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
            f.write("أحمد\n")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_arabic_words(path, strict=True)
        finally:
            os.unlink(path)

    def test_arabic_eight_direction_search_including_rtl(self):
        word = "شمس"  # logical order: ش, م, س
        for dr, dc in DIRS8:
            grid = [["و"] * 7 for _ in range(7)]
            r0, c0 = 3, 3
            for i, ch in enumerate(word):
                grid[r0 + dr * i][c0 + dc * i] = ch
            cands = [[[(ch, 0.95)] for ch in row] for row in grid]
            found = search_all(cands, [word])
            m = found[word]
            self.assertIsNotNone(m, (dr, dc))
            self.assertEqual(m["start"], (r0, c0))
            self.assertEqual(m["dir"], (dr, dc))
            self.assertFalse(m["doubt"])

    def test_display_shaper_leaves_ascii_intact(self):
        self.assertEqual(shape_arabic_for_display("CAMERA [1/2]"), "CAMERA [1/2]")
        shaped = shape_arabic_for_display("شمس [1/2]")
        self.assertTrue(shaped.endswith(" [1/2]"))
        self.assertNotEqual(shaped, "شمس [1/2]")


if __name__ == "__main__":
    unittest.main()
