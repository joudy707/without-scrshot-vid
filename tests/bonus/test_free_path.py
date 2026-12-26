"""Unit tests for Bonus B2: Free-Path (Wasla-style) Search & Overlay."""
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ar_wordsearch.grid import DIRS8
from bonus.free_path import Trie, find_free_paths_exact, search_free_path_all
from bonus.visualization.free_path_overlay import FreePathOverlay


def _grid_to_cands(rows, conf=0.95):
    return [[[(ch, conf)] for ch in row] for row in rows]


def _is_valid_path(cells, grid, word):
    if len(cells) != len(word):
        return False
    if len(set(cells)) != len(cells):  # no cell reuse
        return False
    rows, cols = len(grid), len(grid[0])
    for i, (r, c) in enumerate(cells):
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        if grid[r][c] != word[i]:
            return False
        if i > 0:
            pr, pc = cells[i - 1]
            if max(abs(r - pr), abs(c - pc)) != 1:
                return False
    return True


class TestFreePathBonus(unittest.TestCase):
    def test_trie_basics_english_and_arabic(self):
        t = Trie(["CAMERA", "CAR", "كتاب", "كتب"])
        self.assertTrue(t.has_word("CAMERA"))
        self.assertTrue(t.has_word("CAR"))
        self.assertFalse(t.has_word("CA"))
        self.assertTrue(t.starts_with("CAM"))
        self.assertTrue(t.has_word("كتاب"))
        self.assertTrue(t.has_word("كتب"))
        self.assertFalse(t.has_word("كت"))
        self.assertEqual(t.word_count, 4)

    def test_bent_word_and_no_cell_reuse(self):
        # CAMERA snakes around a corner using orthogonal + diagonal moves
        grid = [
            "CXXXX",
            "XAMXX",
            "XXEXX",
            "XXRXX",
            "XAXZZ",
        ]
        # Path: (0,0)C -> (1,1)A -> (1,2)M -> (2,2)E -> (3,2)R -> (4,1)A
        found = search_free_path_all(_grid_to_cands(grid), ["CAMERA", "MISSING"])
        m = found["CAMERA"]
        self.assertIsNotNone(m)
        self.assertFalse(m["doubt"])
        self.assertTrue(_is_valid_path(m["cells"], grid, "CAMERA"))
        self.assertEqual(m["start"], (0, 0))
        self.assertEqual(m["end"], (4, 1))
        self.assertIsNone(found["MISSING"])

    def test_prevents_cell_reuse(self):
        # Only one A next to B; "ABA" must NOT reuse the same A cell
        grid = [
            "AB",
            "XX",
        ]
        found = search_free_path_all(_grid_to_cands(grid), ["ABA"])
        self.assertIsNone(found["ABA"])

    def test_all_eight_neighbors_reachable(self):
        for dr, dc in DIRS8:
            grid = [["Z"] * 5 for _ in range(5)]
            r0, c0 = 2, 2
            grid[r0][c0] = "A"
            grid[r0 + dr][c0 + dc] = "B"
            grid[r0 + dr][c0 + dc] = "B"
            # Add a bend to C orthogonal to (r0+dr, c0+dc) inside bounds
            found = search_free_path_all(_grid_to_cands(grid), ["AB"])
            m = found["AB"]
            self.assertIsNotNone(m, (dr, dc))
            self.assertEqual(m["cells"], [(r0, c0), (r0 + dr, c0 + dc)])

    def test_multiple_paths_and_deterministic_order(self):
        # 2x2 diamond gives multiple distinct valid paths for "ABC"
        grid = [
            "AB",
            "BC",
        ]
        f1 = search_free_path_all(_grid_to_cands(grid), ["ABC"])
        f2 = search_free_path_all(_grid_to_cands(grid), ["ABC"])
        m1, m2 = f1["ABC"], f2["ABC"]
        self.assertEqual(m1["path_count"], 2)
        self.assertEqual([p["cells"] for p in m1["all"]], [p["cells"] for p in m2["all"]])
        for p in m1["all"]:
            self.assertTrue(_is_valid_path(p["cells"], grid, "ABC"))

    def test_overlapping_and_repeated_letters(self):
        grid = [
            "CAX",
            "XTR",
            "XXX",
        ]
        found = search_free_path_all(_grid_to_cands(grid), ["CAT", "CAR", "ART"])
        for w in ("CAT", "CAR", "ART"):
            self.assertIsNotNone(found[w], w)
            self.assertTrue(_is_valid_path(found[w]["cells"], grid, w))
        # CAT and CAR share (0,0) and (0,1)
        self.assertEqual(found["CAT"]["cells"][0], found["CAR"]["cells"][0])
        self.assertEqual(found["CAT"]["cells"][1], found["CAR"]["cells"][1])

    def test_custom_neighbor_map_is_respected(self):
        grid = ["AB", "XX"]
        # Supply an empty neighbor map -> no step allowed
        empty_map = {(r, c): [] for r in range(2) for c in range(2)}
        found = search_free_path_all(_grid_to_cands(grid), ["AB"], neighbor_map=empty_map)
        self.assertIsNone(found["AB"])

    def test_tolerant_search_only_uses_low_confidence_cells(self):
        # Low-conf cell (1,2) allows bent match C->A->T
        cands = [
            [[("C", 0.95)], [("X", 0.95)], [("X", 0.95)]],
            [[("X", 0.95)], [("A", 0.95)], [("Q", 0.52), ("T", 0.50)]],
        ]
        found = search_free_path_all(cands, ["CAT"], tolerant=True)
        self.assertIsNotNone(found["CAT"])
        self.assertTrue(found["CAT"]["doubt"])
        self.assertEqual(found["CAT"]["cells"], [(0, 0), (1, 1), (1, 2)])

        # Confident cell alternative must be rejected
        conf_cands = [
            [[("C", 0.99), ("B", 0.30)], [("A", 0.99)], [("T", 0.99)]],
        ]
        found2 = search_free_path_all(conf_cands, ["BAT"], tolerant=True)
        self.assertIsNone(found2["BAT"])

    def test_bounded_mode_explicitly_marks_truncation(self):
        grid = [["A"] * 4 for _ in range(4)]
        found, stats = find_free_paths_exact(
            _grid_to_cands(grid), ["AAAA"], max_paths_per_word=5, max_nodes=5000
        )
        m = found["AAAA"]
        self.assertIsNotNone(m)
        self.assertEqual(m["path_count"], 5)
        self.assertTrue(m["truncated"])
        self.assertEqual(m["mode"], "bounded")
        self.assertIn("AAAA", stats.truncated_words)

    def test_arabic_unicode_free_path(self):
        grid = [
            ["ك", "س", "م"],
            ["ت", "ا", "ب"],
        ]
        found = search_free_path_all(_grid_to_cands(grid), ["كتاب"])
        m = found["كتاب"]
        self.assertIsNotNone(m)
        self.assertEqual(m["cells"], [(0, 0), (1, 0), (1, 1), (1, 2)])

    def test_overlay_build_render_and_cycle(self):
        grid = ["AB", "BC"]
        words = ["ABC"]
        found = search_free_path_all(_grid_to_cands(grid), words)
        ov = FreePathOverlay(cell_px=48)
        ov.build(found, words, rows=2, cols=2, k=0)
        self.assertTrue(ov.alpha.any())
        self.assertEqual(ov.active_path_label("ABC", found), " [1/2]")
        cycled = ov.cycle_next(words, found)
        self.assertEqual(cycled["ABC"], (2, 2))
        self.assertEqual(ov.active_path_label("ABC", found), " [2/2]")
        ov.build(found, words, rows=2, cols=2, k=0)

        frame = np.full((300, 300, 3), 240, np.uint8)
        quad = np.float32([[50, 50], [200, 60], [210, 210], [40, 200]])
        before = frame.copy()
        ov.render(frame, quad, free=None)
        self.assertFalse(np.array_equal(frame, before))


if __name__ == "__main__":
    unittest.main()
