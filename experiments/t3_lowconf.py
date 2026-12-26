"""Show the 5 least certain cells with their top 3 candidates (T3).
Orange frame = read wrongly.
Usage: python experiments/t3_lowconf.py results/T2/t2_warp_NAME.png data/truth/truth_X.txt"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.reader import LetterReader

warped = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
if warped is None:
    raise SystemExit(f"Could not read image: {sys.argv[1]}")
truth = open(sys.argv[2], encoding="utf-8").read().split()
grid = LetterReader().read_grid(warped)
# unreadable cells (no candidates) are left out: there is nothing to compare
cells = sorted((o[0][1], r, c) for r, row in enumerate(grid) for c, o in enumerate(row) if o)[:5]

tiles = []
for score, r, c in cells:
    tile = np.full((230, 170, 3), 255, np.uint8)
    cell = cv2.resize(warped[r * 48:(r + 1) * 48, c * 48:(c + 1) * 48], (120, 120), interpolation=cv2.INTER_CUBIC)
    tile[10:130, 25:145] = cv2.cvtColor(cell, cv2.COLOR_GRAY2BGR)
    options = grid[r][c]
    wrong = not options or options[0][0] != truth[r][c]
    cv2.rectangle(tile, (2, 2), (167, 227), (0, 140, 255) if wrong else (90, 50, 20), 3)
    cv2.putText(tile, f"true: {truth[r][c]}", (15, 150), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    lines = [f"{i}. {ch}  {val:.2f}" for i, (ch, val) in enumerate(options, 1)]
    for i, text in enumerate(lines):
        cv2.putText(tile, text, (15, 175 + i * 22), 0, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    tiles.append(tile)
    print(f"row {r + 1} col {c + 1}: true {truth[r][c]}  top3 {[(ch, round(v, 2)) for ch, v in options]}")

ROOT = os.path.join(os.path.dirname(__file__), "..")
out_dir = os.path.join(ROOT, "results", "T3")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "t3_lowconf_" + os.path.basename(sys.argv[1]))
cv2.imwrite(out, np.hstack(tiles))
print("saved", out)
