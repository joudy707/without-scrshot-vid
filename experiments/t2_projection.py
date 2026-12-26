"""Draw the ink projection profiles used to count rows and columns (T2).
Usage: python experiments/t2_projection.py results/T2/t2_warp_NAME.png"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.grid import _fit_axis, _letter_ink

BLUE, ORANGE, BLACK = (180, 110, 30), (0, 140, 255), (30, 30, 30)


def plot(profile, name, width=900, height=320):
    _, n, start, end = _fit_axis(profile)          # same function the detector uses
    img = np.full((height, width, 3), 255, np.uint8)
    top, bottom, left = 60, height - 50, 20
    sx = (width - 2 * left) / len(profile)
    sy = (bottom - top) / max(profile.max(), 1)
    pts = np.int32([(left + i * sx, bottom - v * sy) for i, v in enumerate(profile)])
    cv2.polylines(img, [pts], False, BLUE, 2, cv2.LINE_AA)
    for i in range(n + 1):                         # cell boundaries
        x = int(left + (start + i * (end - start) / n) * sx)
        cv2.line(img, (x, top - 10), (x, bottom), ORANGE, 1, cv2.LINE_AA)
    cv2.putText(img, f"{name} found: {n}", (left, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, BLACK, 2, cv2.LINE_AA)
    cv2.putText(img, f"ink per {name[:-1]}    period = {(end - start) / n:.1f} px", (left, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 1, cv2.LINE_AA)
    return img, n


def main(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"Could not read image: {path}")
    ink, _ = _letter_ink(gray)                     # letters only, frame lines removed
    if ink is None:
        raise SystemExit("No letters found in this image")
    cols_img, cols = plot(ink.sum(0) / 255.0, "columns")
    rows_img, rows = plot(ink.sum(1) / 255.0, "rows")
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results", "T2")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "t2_projection_" + os.path.basename(path))
    cv2.imwrite(out, np.vstack([cols_img, rows_img]))
    print(f"rows: {rows}  columns: {cols}  saved: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
