"""Run: python tests/test_search.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.search import find_word, low_cells, search_all
from ar_wordsearch.app import load_words

GRID = ["LEVEL",
        "CATXX",
        "AXXXX",
        "RXXXX",
        "EDGEX",
        "EDGEX"]


def test_search():
    cands = [[[(ch, 1.0)] for ch in row] for row in GRID]
    found = search_all(cands, ["LEVEL", "CAT", "CAR", "EDGE", "ROBOT"])
    assert len(found["LEVEL"]["all"]) == 1                 # palindrome: once
    assert found["CAT"]["cells"][0] == found["CAR"]["cells"][0]   # crossing at C
    assert sorted(p["start"] for p in found["EDGE"]["all"]) == [(4, 0), (5, 0)]  # repeated
    assert found["ROBOT"] is None


def test_all_eight_directions_and_result_fields():
    word = "CAT"
    directions = {
        "right": (0, 1), "left": (0, -1), "down": (1, 0), "up": (-1, 0),
        "down_right": (1, 1), "up_left": (-1, -1),
        "down_left": (1, -1), "up_right": (-1, 1),
    }
    for name, (dr, dc) in directions.items():
        grid = [["X"] * 7 for _ in range(7)]
        start = (3, 3)
        for i, ch in enumerate(word):
            grid[start[0] + dr * i][start[1] + dc * i] = ch
        cands = [[[(ch, 1.0)] for ch in row] for row in grid]
        result = find_word(cands, word)
        assert result is not None, name
        assert result["start"] == start, name
        assert result["dir"] == (dr, dc), name
        assert result["cells"] == [(start[0] + dr * i, start[1] + dc * i)
                                   for i in range(len(word))], name
        assert result["doubt"] is False, name


def test_word_file_loading():
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as file:
        file.write(" cat \n\nPixel\nEDGE  \n")
        path = file.name
    try:
        assert load_words(path) == ["CAT", "PIXEL", "EDGE"]
    finally:
        os.unlink(path)


def test_tolerant_search_uses_low_confidence_alternatives_and_marks_doubt():
    grid = [[[("C", 0.95)], [("A", 0.95)], [("X", 0.52), ("T", 0.50)],
             [("X", 0.95)], [("X", 0.95)]]]
    found = search_all(grid, ["CAT"])
    assert found["CAT"] is not None
    assert found["CAT"]["doubt"] is True
    assert found["CAT"]["cells"] == [(0, 0), (0, 1), (0, 2)]


def test_tolerant_search_rejects_alternative_in_confident_cell():
    grid = [[[("C", 0.99), ("B", 0.40)], [("A", 0.99)], [("T", 0.99)],
             [("X", 0.99)], [("X", 0.99)]]]
    assert low_cells(grid) == set()
    assert search_all(grid, ["BAT"])["BAT"] is None


def test_exact_match_is_not_marked_doubtful():
    grid = [[[("C", 0.99)], [("A", 0.98)], [("T", 0.97)], [("X", 0.99)]]]
    found = search_all(grid, ["CAT"])["CAT"]
    assert found is not None and found["doubt"] is False


if __name__ == "__main__":
    test_search()
    test_all_eight_directions_and_result_fields()
    test_word_file_loading()
    test_tolerant_search_uses_low_confidence_alternatives_and_marks_doubt()
    test_tolerant_search_rejects_alternative_in_confident_cell()
    test_exact_match_is_not_marked_doubtful()
    print("search tests OK")
