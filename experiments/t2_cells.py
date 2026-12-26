"""Visualize cell centers and neighbors for one detected grid.

Usage: python experiments/t2_cells.py path/to/image.jpg
Saves a marked image in results/T2/ and prints one center cell and one corner cell.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid


def main(path):
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Could not read image: {path}")
    result = detect_grid(image)
    if not result.found:
        raise SystemExit(f"Grid not detected: {result.reason}")

    middle = (result.rows // 2, result.cols // 2)
    corner = (0, 0)
    center_neighbors = result.neighbors(*middle)
    corner_neighbors = result.neighbors(*corner)
    out = image.copy()

    def mark(cell, neighbors, color, label):
        r, c = cell
        points = [cell] + neighbors
        for rr, cc in points:
            x, y = np.rint(result.centers_img[rr, cc]).astype(int)
            cv2.circle(out, (x, y), 9, color, -1, cv2.LINE_AA)
            cv2.circle(out, (x, y), 11, (0, 0, 0), 2, cv2.LINE_AA)
        x, y = np.rint(result.centers_img[r, c]).astype(int)
        cv2.putText(out, label, (x + 12, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2, cv2.LINE_AA)

    mark(middle, center_neighbors, (0, 220, 0), "CENTER (green)")
    mark(corner, corner_neighbors, (0, 140, 255), "CORNER (orange)")
    os.makedirs(os.path.join(ROOT, "results", "T2"), exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    output = os.path.join(ROOT, "results", "T2", f"t2_cells_{base}.png")
    cv2.imwrite(output, out)

    print(f"Grid: {result.rows} rows x {result.cols} columns")
    for label, cell, neighbors in (("center", middle, center_neighbors),
                                   ("corner", corner, corner_neighbors)):
        x, y = result.centers_img[cell]
        print(f"{label} cell {cell}: center=({x:.1f}, {y:.1f}), neighbors={neighbors}")
    print(f"Saved image: {output}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
