"""T3 report: confusion matrix, error images, and filter effect on letter reading.
Run from cv_pr:  python experiments/t3_report.py"""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.grid import detect_grid

RESULTS = os.path.join(ROOT, "results")
# which saved warp images belong to which paper (snapshot numbers)
PAPERS = {
    "truth_paper1.txt": ["1797186999750", "1797187023586", "1797249471985",
                         "1797249478476", "1797186816768", "1797186821849"],
    "truth_paper3.txt": ["1797431265539", "1797431267810", "1797431271265"],
}
ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load():
    if len(sys.argv) >= 3:
        image = cv2.imread(sys.argv[1])
        truth = open(sys.argv[2], encoding="utf-8").read().split()
        if image is None:
            return []
        grid = detect_grid(image)
        return [] if not grid.found else [(os.path.basename(sys.argv[1]), grid.warped, truth)]
    data = []
    for truth_file, ids in PAPERS.items():
        truth = open(os.path.join(ROOT, "experiments", "Truth", truth_file)).read().split()
        for i in ids:
            files = glob.glob(os.path.join(RESULTS, f"*warp*{i}*.png"))
            if files:
                data.append((i, cv2.imread(files[0], 0), truth))
            else:
                print("missing warp image:", i)
    return data


def evaluate(reader, data, change=lambda g: g):
    matrix, errors, total = np.zeros((26, 26), int), [], 0
    for name, gray, truth in data:
        grid = reader.read_grid(change(gray))
        for r, row in enumerate(truth):
            for c, true in enumerate(row):
                read = grid[r][c][0][0] if grid[r][c] else "?"
                total += 1
                if read != "?":
                    matrix[ABC.index(true), ABC.index(read)] += 1
                if read != true:
                    errors.append((name, r, c, true, read, gray[r * 48:r * 48 + 48, c * 48:c * 48 + 48]))
    return matrix, errors, (total - len(errors)) / total


def draw_matrix(matrix, path, s=24):
    img = np.full((s * 27, s * 27), 255, np.uint8)
    frac = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    for i, ch in enumerate(ABC):
        for pos in ((0, s * (i + 1) + 17), (s * (i + 1) + 6, 17)):
            cv2.putText(img, ch, (pos[0] + 4, pos[1]), 0, 0.5, 0, 1, cv2.LINE_AA)
        for j in range(26):
            x, y = s * (j + 1), s * (i + 1)
            img[y:y + s, x:x + s] = int(255 * (1 - frac[i, j]))
            cv2.rectangle(img, (x, y), (x + s, y + s), 200, 1)
            if matrix[i, j]:
                cv2.putText(img, str(matrix[i, j]), (x + 3, y + 16), 0, 0.35,
                            255 if frac[i, j] > 0.5 else 0, 1, cv2.LINE_AA)
    cv2.imwrite(path, img)          # rows = true letter, columns = read letter


def noisy(sigma):
    return lambda g: np.clip(g + np.random.default_rng(0).normal(0, sigma, g.shape), 0, 255).astype(np.uint8)


def motion(k):
    return lambda g: cv2.filter2D(g, -1, np.full((1, k), 1 / k))


FILTERS = {"none": lambda g: g,
           "gaussian": lambda g: cv2.GaussianBlur(g, (5, 5), 0),
           "median": lambda g: cv2.medianBlur(g, 5),
           "bilateral": lambda g: cv2.bilateralFilter(g, 9, 75, 75)}
DAMAGE = {"clean": lambda g: g, "noise10": noisy(10), "noise20": noisy(20),
          "noise40": noisy(40), "motion5": motion(5), "motion9": motion(9)}


def main():
    data, reader = load(), LetterReader()
    if not data:
        print("No warp images found in results/")
        return
    matrix, errors, acc = evaluate(reader, data)
    print(f"{len(data)} images, accuracy {acc:.1%}, errors {len(errors)}")
    draw_matrix(matrix, os.path.join(RESULTS, "t3_confusion.png"))
    np.savetxt(os.path.join(RESULTS, "t3_confusion.csv"), matrix, fmt="%d", delimiter=",",
               header=",".join(ABC), comments="")

    tiles = []
    for name, r, c, true, read, cell in errors[:40]:
        tile = np.full((120, 96), 255, np.uint8)
        tile[:96] = cv2.resize(cell, (96, 96), interpolation=cv2.INTER_CUBIC)
        cv2.putText(tile, f"{true}->{read}", (14, 114), 0, 0.55, 0, 1, cv2.LINE_AA)
        tiles.append(tile)
    if tiles:
        tiles += [np.full((120, 96), 255, np.uint8)] * (-len(tiles) % 8)
        cv2.imwrite(os.path.join(RESULTS, "t3_errors.png"),
                    np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))

    lines = ["damage," + ",".join(FILTERS)]
    for dname, damage in DAMAGE.items():
        accs = [evaluate(reader, data, lambda g: f(damage(g)))[2] for f in FILTERS.values()]
        lines.append(dname + "," + ",".join(f"{a:.3f}" for a in accs))
        print(lines[-1])
    with open(os.path.join(RESULTS, "t3_filters.csv"), "w") as out:
        out.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
