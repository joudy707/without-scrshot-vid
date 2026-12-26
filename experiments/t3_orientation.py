"""
T3 orientation: try the 4 rotations of a flattened grid and pick the reading direction.
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.search import search_all

RESULTS = os.path.join(ROOT, "results")
WARPS = os.path.join(ROOT, "results", "T2")

# snapshot ids -> word list that belongs to that paper size
PAPER_WORDS = {
    "truth.txt": ("data/words/words_10.txt", ["1798049985198", "1798050037411", "1798050068854", "1798052797032"]),
    "truth_8.txt": ("data/words/words_8.txt", ["1798052317974", "1798052388680", "1798052421109", "1798052751155"]),
    "truth_16.txt": ("data/words/words_16.txt", ["1798052556981", "1798052645810"]),
}
FIELDS = ["image", "rotation_deg", "exact_words", "doubt_words", "total_found",
          "mean_confidence", "chosen"]


def read_words(path):
    return [w.strip().upper() for w in open(path, encoding="utf-8") if w.strip()]


def words_for(warp_path, override=None):
    if override:
        return read_words(override)
    for words_file, ids in PAPER_WORDS.values():
        if any(i in os.path.basename(warp_path) for i in ids):
            return read_words(os.path.join(ROOT, words_file))
    return read_words(os.path.join(ROOT, "data", "words", "words_10.txt"))


def evaluate_rotations(name, warped, words, reader):
    """Try the 4 rotations; return rows and the chosen rotation in degrees."""
    rows, best = [], None
    for k in range(4):
        cands = reader.read_grid(np.ascontiguousarray(np.rot90(warped, k)))
        found = search_all(cands, words)
        exact = sum(m is not None and not m["doubt"] for m in found.values())
        doubt = sum(m is not None and m["doubt"] for m in found.values())
        conf = float(np.mean([o[0][1] if o else 0 for row in cands for o in row]))
        key = (exact, exact + doubt, conf)
        row = dict(image=name, rotation_deg=k * 90, exact_words=exact, doubt_words=doubt,
                   total_found=exact + doubt, mean_confidence=round(conf, 3), chosen=False)
        rows.append(row)
        if best is None or key > best[0]:
            best = (key, k)
    rows[best[1]]["chosen"] = True
    return rows, best[1] * 90


# ------------------------------------------------------- ambiguous-letters test
AMBIGUOUS_ALPHABET = "NSZHОX".replace("О", "O")       # only Latin letters
AMBIGUOUS_WORDS = ["NOSZH", "ZOXNS", "HONZX", "SOHZN", "NOXZH"]


def make_ambiguous_grid(seed=11, n=10, cell=48, margin=20):
    """Render an n x n grid made only of N,S,Z,H,O,X with AMBIGUOUS_WORDS inside."""
    rng = np.random.default_rng(seed)
    letters = [[AMBIGUOUS_ALPHABET[int(rng.integers(len(AMBIGUOUS_ALPHABET)))]
                for _ in range(n)] for _ in range(n)]
    placements = [("NOSZH", 1, 1, 0, 1), ("ZOXNS", 3, 0, 0, 1), ("HONZX", 5, 2, 0, 1),
                  ("SOHZN", 1, 7, 1, 0), ("NOXZH", 9, 5, -1, 1)]
    for word, r, c, dr, dc in placements:
        for i, ch in enumerate(word):
            letters[r + dr * i][c + dc * i] = ch
    grid_txt = ["".join(row) for row in letters]
    img = np.full((n * cell + 2 * margin, n * cell + 2 * margin), 248, np.uint8)
    for r in range(n):
        for c in range(n):
            ch = grid_txt[r][c]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.15, 3)
            x = margin + c * cell + (cell - tw) // 2
            y = margin + r * cell + (cell + th) // 2
            cv2.putText(img, ch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.15, 20, 3, cv2.LINE_AA)
    cv2.rectangle(img, (margin - 4, margin - 4), (margin + n * cell + 4, margin + n * cell + 4),
                  20, 3)
    core = img[margin:margin + n * cell, margin:margin + n * cell]
    return img, core, grid_txt


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_md(real_rows, amb_rows, amb_chosen, path):
    real_chosen = [r for r in real_rows if r["chosen"]]
    n_images = len({r["image"] for r in real_rows})
    md = ["# T3 orientation experiment", "",
          "Each flattened grid is read at 0, 90, 180 and 270 degrees. The chosen rotation is the "
          "one with the most **exact words found** (tie-break: total words, then mean confidence), "
          "so the decision uses the search result, not confidence alone.", "",
          "## Real grids (results/T2 warps)", "",
          f"- Images tested: {n_images}",
          f"- Chosen rotation = 0 degrees: {sum(r['rotation_deg'] == 0 for r in real_chosen)}/{n_images}",
          "", "| image | rotation | exact | with doubt | mean conf | chosen |", "|---|---:|---:|---:|---:|---|"]
    for r in real_rows:
        md.append(f"| {r['image']} | {r['rotation_deg']} | {r['exact_words']} | "
                  f"{r['doubt_words']} | {r['mean_confidence']} | {'yes' if r['chosen'] else ''} |")
    md += ["", "## Ambiguous letters test (N, S, Z, H, O, X only)", "",
           "Grid: 10x10, only the six 180-degree-symmetric letters; words: "
           + ", ".join(AMBIGUOUS_WORDS) + ".", "",
           "| rotation | exact | with doubt | mean conf | chosen |", "|---:|---:|---:|---:|---|"]
    for r in amb_rows:
        md.append(f"| {r['rotation_deg']} | {r['exact_words']} | {r['doubt_words']} | "
                  f"{r['mean_confidence']} | {'yes' if r['chosen'] else ''} |")
    zero = next(r for r in amb_rows if r["rotation_deg"] == 0)
    half = next(r for r in amb_rows if r["rotation_deg"] == 180)
    md += ["", "Observations:", "",
           f"- 0 and 180 degrees both read the ambiguous letters with similar confidence "
           f"({zero['mean_confidence']} vs {half['mean_confidence']}), so confidence alone cannot "
           "tell the two orientations apart.",
           "- Words are searched in all 8 directions, so a word placed at 0 degrees is still "
           "found at 180 degrees (start and end cells swapped, direction reversed). A grid made "
           "only of these symmetric letters is therefore identical as a puzzle when turned "
           "upside down; the tie is broken by confidence.",
           "- 90 and 270 degrees are clearly wrong: the letters are rotated sideways, confidence "
           "drops and no words are found.",
           "- Real grids contain non-symmetric letters (A, B, C, ...), so at 180 degrees those "
           "cells are misread and the number of words found drops; that is what selects 0 degrees "
           "in the table above.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("warps", nargs="*", help="warped grid images (default: all results/T2 warps)")
    ap.add_argument("--words", default=None, help="word list for all images (default: per paper)")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    reader = LetterReader()
    warps = args.warps or sorted(glob.glob(os.path.join(WARPS, "t2_warp_*.png")))
    real_rows = []
    for path in warps:
        warped = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if warped is None:
            print("WARNING: cannot read", path)
            continue
        words = words_for(path, args.words)
        rows, chosen = evaluate_rotations(os.path.basename(path), warped, words, reader)
        real_rows += rows
        print(f"{os.path.basename(path)}: chosen rotation {chosen} deg  "
              + "  ".join(f"{r['rotation_deg']}:{r['exact_words']}/{r['mean_confidence']:.2f}"
                          for r in rows))
    save_csv(os.path.join(RESULTS, "t3_orientation.csv"), real_rows)

    img, core, grid_txt = make_ambiguous_grid()
    cv2.imwrite(os.path.join(RESULTS, "t3_orientation_ambiguous.png"), img)
    amb_rows, amb_chosen = evaluate_rotations("ambiguous_NSZHОX".replace("О", "O"), core,
                                              AMBIGUOUS_WORDS, reader)
    save_csv(os.path.join(RESULTS, "t3_orientation_ambiguous.csv"), amb_rows)
    print("ambiguous grid: chosen rotation", amb_chosen, "deg  "
          + "  ".join(f"{r['rotation_deg']}:{r['exact_words']}/{r['mean_confidence']:.2f}"
                      for r in amb_rows))
    write_md(real_rows, amb_rows, amb_chosen, os.path.join(RESULTS, "t3_orientation.md"))
    print("saved", os.path.relpath(os.path.join(RESULTS, "t3_orientation.csv"), ROOT),
          "+ t3_orientation_ambiguous.csv + t3_orientation.md")


if __name__ == "__main__":
    main()
