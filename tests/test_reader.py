"""Run: python tests/test_reader.py"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.reader import LetterReader


def cell(ch=""):
    img = np.full((48, 48), 220, np.uint8)
    if ch:
        (w, h), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(img, ch, ((48 - w) // 2, (48 + h) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, 40, 2, cv2.LINE_AA)
    return img


def test_reader():
    reader = LetterReader()
    assert reader.read_cell(cell()) == []                    # empty cell
    for ch in "AEHKLTX":                                     # easy letters
        top = reader.read_cell(cell(ch))
        assert top[0][0] == ch, (ch, top)
        assert len(top) == 3 and top[0][1] >= top[1][1]      # 3 candidates, sorted


if __name__ == "__main__":
    test_reader()
    print("reader tests OK")
