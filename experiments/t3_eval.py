"""T3 reader evaluation with automatic orientation and the holes feature.

Usage (from the project root):
    python experiments/t3_eval.py
        Evaluate all saved warps in results/T2/t2_warp_*.png, each with its own
        truth file and word list.
    python experiments/t3_eval.py results/T2/t2_warp_snap_1798052645810.png
        Evaluate specific warp image(s).

Writes results/t3_eval.csv with one row per (image, use_holes):
    image, use_holes, rotation_deg, correct, cells, misread, unreadable,
    accuracy_pct, ms, exact_words, doubt_words
"""
import csv
import glob
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.search import letters, solve

RESULTS = os.path.join(ROOT, "results")
WARPS = os.path.join(ROOT, "results", "T2")

PAPERS = {
    "truth.txt": ("data/words/words_10.txt", ["1798049985198", "1798050037411", "1798050068854", "1798052797032"]),
    "truth_8.txt": ("data/words/words_8.txt", ["1798052317974", "1798052388680", "1798052421109", "1798052751155"]),
    "truth_16.txt": ("data/words/words_16.txt", ["1798052556981", "1798052645810"]),
}


def read_words(path):
    return [w.strip().upper() for w in open(path, encoding="utf-8") if w.strip()]


def paper_for(path):
    name = os.path.basename(path)
    for truth_file, (words_file, ids) in PAPERS.items():
        if any(i in name for i in ids):
            truth = open(os.path.join(ROOT, "data", "truth", truth_file),
                         encoding="utf-8").read().split()
            return truth, read_words(os.path.join(ROOT, words_file))
    truth = open(os.path.join(ROOT, "data", "truth", "truth.txt"),
                 encoding="utf-8").read().split()
    return truth, read_words(os.path.join(ROOT, "data", "words", "words_10.txt"))


def main():
    os.makedirs(RESULTS, exist_ok=True)
    files = [f for a in sys.argv[1:] for f in sorted(glob.glob(a))]
    if not files:
        files = sorted(glob.glob(os.path.join(WARPS, "t2_warp_*.png")))
    if not files:
        raise SystemExit("No warp images found in results/T2/")

    rows = []
    for use_holes in (False, True):
        reader = LetterReader(use_holes=use_holes)
        print(f"\n=== hole feature: {use_holes}")
        for path in files:
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                print("WARNING: cannot read", path)
                continue
            truth, words = paper_for(path)
            t0 = time.perf_counter()
            res = solve(reader, gray, words)
            ms = (time.perf_counter() - t0) * 1000
            read = letters(res["cands"])
            correct = cells = misread = unreadable = 0
            for r, truth_row in enumerate(truth):
                for c, true in enumerate(truth_row):
                    got = read[r][c] if r < len(read) and c < len(read[r]) else "."
                    cells += 1
                    if got == ".":
                        unreadable += 1
                    elif got == true:
                        correct += 1
                    else:
                        misread += 1
            exact = sum(m is not None and not m["doubt"] for m in res["found"].values())
            doubt = sum(m is not None and m["doubt"] for m in res["found"].values())
            row = {
                "image": os.path.basename(path), "use_holes": use_holes,
                "rotation_deg": res["k"] * 90, "correct": correct, "cells": cells,
                "misread": misread, "unreadable": unreadable,
                "accuracy_pct": round(100.0 * correct / max(cells, 1), 2),
                "ms": round(ms, 1), "exact_words": exact, "doubt_words": doubt,
            }
            rows.append(row)
            print(f"{row['image'][-26:]}: rot={row['rotation_deg']:>3} "
                  f"correct={correct}/{cells} ({row['accuracy_pct']}%) "
                  f"words={exact}+{doubt}? {ms:.0f}ms")

    path = os.path.join(RESULTS, "t3_eval.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "use_holes", "rotation_deg",
                                                "correct", "cells", "misread", "unreadable",
                                                "accuracy_pct", "ms", "exact_words",
                                                "doubt_words"])
        writer.writeheader()
        writer.writerows(rows)
    print("saved", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
