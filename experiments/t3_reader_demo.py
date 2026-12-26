"""Visual letter-reader demo on an image containing a word-search grid.

Usage: python experiments/t3_reader_demo.py path/to/image.jpg
Saves a warped grid annotated with the predicted letter and top candidates.
"""
import os
import sys

import cv2

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LetterReader


def main(path):
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Could not read image: {path}")
    grid = detect_grid(image)
    if not grid.found:
        raise SystemExit(f"Grid not detected: {grid.reason}")

    reader = LetterReader()
    annotated = cv2.cvtColor(grid.warped, cv2.COLOR_GRAY2BGR)
    lines = [f"Grid {grid.rows}x{grid.cols}"]
    for r in range(grid.rows):
        row = []
        for c in range(grid.cols):
            cell = grid.cell_image(r, c)
            candidates = reader.read_cell(cell)
            x, y = c * grid.cell_px, r * grid.cell_px
            cv2.rectangle(annotated, (x, y), (x + grid.cell_px, y + grid.cell_px),
                          (100, 100, 100), 1)
            if candidates:
                letter, score = candidates[0]
                row.append(letter)
                cv2.putText(annotated, letter, (x + 5, y + 23),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 180, 0), 2, cv2.LINE_AA)
                short = " ".join(f"{ch}:{val:.2f}" for ch, val in candidates)
                cv2.putText(annotated, short, (x + 2, y + 41),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.23, (20, 20, 220), 1, cv2.LINE_AA)
                lines.append(f"({r},{c}) -> {letter}, score={score:.3f}, top3={candidates}")
            else:
                row.append("?")
                cv2.putText(annotated, "?", (x + 12, y + 29),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2, cv2.LINE_AA)
                lines.append(f"({r},{c}) -> unreadable, top3=[]")
        print("".join(row))

    out_dir = os.path.join(ROOT, "results", "T3")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    image_out = os.path.join(out_dir, f"t3_reader_{base}.png")
    text_out = os.path.join(out_dir, f"t3_reader_{base}.txt")
    cv2.imwrite(image_out, annotated)
    with open(text_out, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print(f"Annotated grid saved: {image_out}")
    print(f"Cell details saved: {text_out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
