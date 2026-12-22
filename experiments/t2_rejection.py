"""Run grid rejection checks on user images and save visual results.

Usage: python experiments/t2_rejection.py image1.jpg [image2.jpg ...]
"""
import csv
import os
import sys

import cv2

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid, draw_overlay


def main(paths):
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            print(f"Could not read: {path}")
            continue
        result = detect_grid(image)
        name = os.path.splitext(os.path.basename(path))[0]
        output = os.path.join(out_dir, f"t2_rejection_{name}.png")
        cv2.imwrite(output, draw_overlay(image, result))
        rows.append([path, result.found, result.rows, result.cols,
                     round(result.score, 3), result.reason, output])
        status = "GRID FOUND" if result.found else "NO GRID"
        print(f"{path}: {status}, saved {output}")

    report = os.path.join(out_dir, "t2_rejection_results.csv")
    with open(report, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "found", "rows", "cols", "score", "reason", "overlay"])
        writer.writerows(rows)
    print(f"Summary saved: {report}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
