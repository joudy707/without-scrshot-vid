"""Targeted P09 regression tests:
- P09.1 diagnostic bundle creation
- P09.2 faint-dot recovery under bright phone-screen bloom/blur
- P09.3 StraightPathOverlay independent straight occurrences + uncertain styling + occlusion
- P09.4 BonusPipeline sparse TRACK recheck & replacement detection
- P09.5 --mirror ordering (recognition uncorrupted, display flipped, status bar readable)
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from bonus.adapters.pipeline_adapter import BonusPipeline, _sample_coords
from bonus.app import solve_single_image
from bonus.arabic.classifier import ArabicLetterReader
from bonus.arabic.make_templates import render_arabic_glyph
from bonus.arabic.segmentation import extract_body_and_dots
from bonus.diagnostics import save_diagnostic_bundle
from bonus.visualization.straight_path_overlay import StraightPathOverlay

FONTS_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")

_LINUX_ARABIC_FONT = "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"
if not os.path.isdir(FONTS_DIR) and os.path.isfile(_LINUX_ARABIC_FONT):
    FONTS_DIR = os.path.dirname(_LINUX_ARABIC_FONT)
    _TAHOMA_ALIAS = os.path.basename(_LINUX_ARABIC_FONT)
else:
    _TAHOMA_ALIAS = "tahoma.ttf"


class TestP09Regressions(unittest.TestCase):
    def test_p09_3_straight_overlay_independent_occurrences_and_occlusion(self):
        words = ["نور", "شمس"]
        found = {
            "نور": {
                "doubt": False,
                "all": [
                    {"cells": [(4, 4), (4, 3), (4, 2)], "doubt": False},
                    {"cells": [(4, 4), (3, 3), (2, 2)], "doubt": False},
                ],
            },
            "شمس": {
                "doubt": True,
                "all": [
                    {"cells": [(1, 1), (1, 2), (1, 3)], "doubt": True},
                ],
            },
        }
        ov = StraightPathOverlay(cell_px=48)
        ov.build(found, words, rows=6, cols=6, k=0)
        self.assertTrue(ov.alpha.any())

        # Both straight occurrences of نور must have distinct colors (no solid blob merge)
        p_horiz = (int(2.5 * 48), int(4.5 * 48))
        p_diag = (int(2.5 * 48), int(2.5 * 48))
        self.assertGreater(int(ov.alpha[p_horiz[1], p_horiz[0]]), 0)
        self.assertGreater(int(ov.alpha[p_diag[1], p_diag[0]]), 0)
        self.assertFalse(np.array_equal(ov.pm[p_horiz[1], p_horiz[0]], ov.pm[p_diag[1], p_diag[0]]))

        # Uncertain match renders non-zero pixels
        p_unc = (int(2.5 * 48), int(1.5 * 48))
        self.assertGreater(int(ov.alpha[p_unc[1], p_unc[0]]), 0)

        # Render with half-grid occlusion mask -> covered area remains untouched
        frame = np.full((360, 360, 3), 240, np.uint8)
        quad = np.float32([[30, 30], [318, 30], [318, 318], [30, 318]])
        free = np.ones((12, 12), bool)
        free[:, :6] = False  # cover left half
        ov.render(frame, quad, free=free)
        # Leftmost pixel of row 4 horiz capsule should be completely hidden (still 240)
        self.assertTrue(np.array_equal(frame[246, 55], np.array([240, 240, 240], np.uint8)))

    def test_p09_5_mirror_preserves_recognition_and_flips_display_only(self):
        path = os.path.join("bonus", "demos", "scene_b2_tilted.png")
        words_path = os.path.join("bonus", "data", "words_free_path.txt")
        frame = cv2.imread(path)
        with open(words_path, encoding="utf-8") as f:
            words = [w.strip().upper() for w in f if w.strip()]

        out_normal = solve_single_image(frame, "free-path", words, mirror_display=False)
        out_mirror = solve_single_image(frame, "free-path", words, mirror_display=True)
        self.assertTrue(out_normal["found_grid"])
        self.assertTrue(out_mirror["found_grid"])
        self.assertEqual(out_normal["matrix"], out_mirror["matrix"])
        self.assertEqual(
            {w: (m["cells"] if m else None) for w, m in out_normal["found"].items()},
            {w: (m["cells"] if m else None) for w, m in out_mirror["found"].items()},
        )
        # Display region above the status bar MUST differ (mirrored horizontally)
        self.assertFalse(np.array_equal(out_normal["annotated_image"][:500], out_mirror["annotated_image"][:500]))
        # Status bar text must be rendered unmirrored regardless of --mirror
        # (verify directly by rendering onto identical blank dark backgrounds with exact same found dict)
        from bonus.visualization.arabic_status import render_status_bar_unicode
        c1 = np.zeros((160, 1280, 3), np.uint8)
        c2 = np.zeros((160, 1280, 3), np.uint8)
        render_status_bar_unicode(c1, words, out_normal["found"], "TRACK", 15.0)
        render_status_bar_unicode(c2, words, out_mirror["found"], "TRACK", 15.0)
        self.assertTrue(np.array_equal(c1, c2))

    def test_p09_4_sparse_sample_coords_and_replacement_reset(self):
        coords = _sample_coords(16, 16, max_samples=20)
        self.assertLessEqual(len(coords), 20)
        self.assertIn((0, 0), coords)
        self.assertIn((15, 15), coords)

        # Verify sparse replacement check triggers reset when >35% disagree
        pipe = BonusPipeline(None, ["AAA"], sparse_track_recheck=True)
        pipe.state = "TRACK"
        pipe.size = (10, 10)
        pipe.k = 0
        pipe.matrix = [["ا"] * 10 for _ in range(10)]
        pipe.free = np.ones((20, 20), bool)
        pipe._job_free = pipe.free.copy()
        diff_sample = {(r, c): [("ب", 0.95)] for r, c in _sample_coords(10, 10, 20)}
        pipe.result = (0, diff_sample)
        pipe._finish()
        self.assertEqual(pipe.changed, 1)
        pipe._finish()
        self.assertEqual(pipe.state, "SEARCH")  # reset after 2 consecutive disagreements!

    def test_p09_2_faint_dot_recovery_under_bloom(self):
        fpath = os.path.join(FONTS_DIR, _TAHOMA_ALIAS)
        reader = ArabicLetterReader()
        for ch in ("ب", "ت", "ق", "ي", "ج"):
            img = render_arabic_glyph(ch, fpath, canvas=160, font_size=92)
            cell = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
            # Simulate glowing blurred phone screen
            bloom = cv2.GaussianBlur(cell, (0, 0), 1.0)
            bloom = np.clip(((bloom.astype(np.float32) / 255.0) ** 0.68) * 255.0, 0, 255).astype(np.uint8)
            seg = extract_body_and_dots(bloom)
            self.assertIsNotNone(seg, ch)
            self.assertGreaterEqual(seg.dot_count, 1, (ch, seg.dot_count, seg.recovered_faint_dots))
            top3 = [x[0] for x in reader.read_cell(bloom)]
            self.assertIn(ch, top3, (ch, top3))

    def test_p09_1_diagnostic_bundle_structure(self):
        tmp = tempfile.mkdtemp()
        try:
            frame = cv2.imread(os.path.join("bonus", "demos", "scene_b1_tilted.png"))
            with open(os.path.join("bonus", "data", "words_ar.txt"), encoding="utf-8") as f:
                words = [w.strip() for w in f if w.strip()]
            out = solve_single_image(frame, "arabic", words, save_diag_dir=tmp)
            ddir = out["diag_dir"]
            self.assertIsNotNone(ddir)
            self.assertTrue(os.path.isfile(os.path.join(ddir, "raw_frame.png")))
            self.assertTrue(os.path.isfile(os.path.join(ddir, "rectified_grid.png")))
            self.assertTrue(os.path.isfile(os.path.join(ddir, "voted_matrix.json")))
            self.assertTrue(os.path.isfile(os.path.join(ddir, "cells", "r0_c0_raw.png")))
            self.assertTrue(os.path.isfile(os.path.join(ddir, "cells", "r0_c0_seg.png")))
            with open(os.path.join(ddir, "voted_matrix.json"), encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["rows"], 10)
            self.assertEqual(meta["cols"], 10)
            self.assertEqual(len(meta["cells"]), 10)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
