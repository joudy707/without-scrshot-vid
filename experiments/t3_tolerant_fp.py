"""T3 tolerant-search false-positive test.

Tolerant search accepts a word when up to 1-2 letters (depending on word length)
can come from the 2nd/3rd candidate of a low-confidence cell. This experiment
measures how often that turns an ABSENT word into a "found" result on clean and
degraded grids.

Run from the project root:
    python experiments/t3_tolerant_fp.py

Reads the saved warps in results/T2/ (each paper uses its own word list) and
writes into results/ (move the t3_tolerant_* files to results/T3/ afterwards):
    t3_tolerant_fp.csv       one row per (condition, image, absent word)
    t3_tolerant_summary.csv  false-positive rate by condition and word length
    t3_tolerant_cases.csv    real "found with doubt" cases for words that ARE
                             in the paper's word list

Definitions:
    found_exact       the word appears with top-1 candidates only
    found_with_doubt  tolerant search returns a match using at least one
                      substitution in a low-confidence cell
    false_positive    found_with_doubt for a word that is NOT in the word list
                      (an exact accidental occurrence is reported separately
                      and is not blamed on tolerant search)
"""
import csv
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.search import find_word, low_cells, search_all

RESULTS = os.path.join(ROOT, "results")
WARPS = os.path.join(ROOT, "results", "T2")
ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

PAPER_WORDS = {
    "truth.txt": ("data/words/words_10.txt", ["1798049985198", "1798050037411", "1798050068854", "1798052797032"]),
    "truth_8.txt": ("data/words/words_8.txt", ["1798052317974", "1798052388680", "1798052421109", "1798052751155"]),
    "truth_16.txt": ("data/words/words_16.txt", ["1798052556981", "1798052645810"]),
}


def read_words(path):
    return [w.strip().upper() for w in open(path, encoding="utf-8") if w.strip()]


def paper_for(warp_path):
    name = os.path.basename(warp_path)
    for truth_file, (words_file, ids) in PAPER_WORDS.items():
        if any(i in name for i in ids):
            return words_file, read_words(os.path.join(ROOT, words_file))
    return "data/words/words_10.txt", read_words(os.path.join(ROOT, "data", "words", "words_10.txt"))


def absent_words(present):
    """Words from absent_1/absent_2 + seeded random 3-7 letter words, not in present."""
    known = set(present)
    for fname in ("data/words/words_10.txt", "data/words/absent_1.txt", "data/words/absent_2.txt", "data/words/words_8.txt", "data/words/words_16.txt"):
        path = os.path.join(ROOT, fname)
        if os.path.isfile(path):
            known.update(read_words(path))
    out = []
    for fname in ("data/words/absent_1.txt", "data/words/absent_2.txt"):
        path = os.path.join(ROOT, fname)
        if os.path.isfile(path):
            for w in read_words(path):
                if w not in present and w not in out:
                    out.append(w)
    rng = np.random.default_rng(123)
    for length in range(3, 8):
        made = 0
        while made < 5:
            w = "".join(ABC[int(i)] for i in rng.integers(0, 26, length))
            if w in known or w in out:
                continue
            out.append(w)
            made += 1
    return out


def degrade(gray, condition):
    if condition == "clean":
        return gray
    if condition.startswith("noise"):
        sigma = float(condition[len("noise"):])
        rng = np.random.default_rng(0)
        return np.clip(gray + rng.normal(0, sigma, gray.shape), 0, 255).astype(np.uint8)
    if condition.startswith("blur"):
        k = int(condition[len("blur"):])
        return cv2.GaussianBlur(gray, (k, k), 0)
    raise ValueError(condition)


CONDITIONS = ["clean", "noise20", "noise40", "blur5"]


def match_substitutions(cands, match):
    """Number of cells in a match whose top-1 candidate is not the word letter."""
    if match is None:
        return 0
    return sum(cands[r][c][0][0] != ch for (r, c), ch in zip(match["cells"], match["word"]))


def tolerant_match(cands, word, low):
    """Same logic as search.search_all for one word, reusing low_cells once."""
    exact = find_word(cands, word)
    if exact is not None:
        return exact
    if len(word) < 3:
        return None
    return find_word(cands, word, max_sub=1 if len(word) < 6 else 2, low=low)


def save_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    reader = LetterReader()
    warps = sorted(glob.glob(os.path.join(WARPS, "t2_warp_*.png")))
    if not warps:
        raise SystemExit("No warps found in results/T2/t2_warp_*.png")

    fp_rows, case_rows = [], []
    for path in warps:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print("WARNING: cannot read", path)
            continue
        name = os.path.basename(path)
        words_file, present = paper_for(path)
        absent = absent_words(present)
        for condition in CONDITIONS:
            cands = reader.read_grid(np.ascontiguousarray(degrade(gray, condition)))
            low = low_cells(cands)
            # absent words: exact vs tolerant
            for word in absent:
                exact = find_word(cands, word)
                match = exact if exact is not None else tolerant_match(cands, word, low)
                doubt = match is not None and match["doubt"]
                subs = match_substitutions(cands, match) if doubt else 0
                fp_rows.append({
                    "condition": condition, "image": name, "word": word,
                    "length": len(word),
                    "found_exact": exact is not None,
                    "found_with_doubt": doubt,
                    "substitutions": subs,
                    "false_positive": doubt,
                })
            # present words: record real doubt matches
            if condition == "clean":
                found = search_all(cands, present)
                for word in present:
                    m = found.get(word)
                    if m is not None and m["doubt"]:
                        case_rows.append({
                            "image": name, "word": word,
                            "cells": ";".join(f"{r},{c}" for r, c in m["cells"]),
                            "substitutions": match_substitutions(cands, m),
                            "in_word_list": True,
                            "correct": "yes",
                        })

    fp_fields = ["condition", "image", "word", "length", "found_exact",
                 "found_with_doubt", "substitutions", "false_positive"]
    save_csv(os.path.join(RESULTS, "t3_tolerant_fp.csv"), fp_fields, fp_rows)

    # summary by condition and length, plus ALL lengths per condition
    summary = []
    for condition in CONDITIONS:
        subset = [r for r in fp_rows if r["condition"] == condition]
        lengths = sorted({r["length"] for r in subset})
        groups = [(length, [r for r in subset if r["length"] == length]) for length in lengths]
        groups.append(("ALL", subset))
        for length, rows in groups:
            tested = len(rows)
            exact = sum(r["found_exact"] for r in rows)
            fps = sum(r["false_positive"] for r in rows)
            summary.append({
                "condition": condition, "length": length, "tested": tested,
                "found_exact": exact, "tolerant_false_positives": fps,
                "fp_rate_pct": round(100.0 * fps / max(tested, 1), 2),
            })
    save_csv(os.path.join(RESULTS, "t3_tolerant_summary.csv"),
             ["condition", "length", "tested", "found_exact",
              "tolerant_false_positives", "fp_rate_pct"], summary)

    save_csv(os.path.join(RESULTS, "t3_tolerant_cases.csv"),
             ["image", "word", "cells", "substitutions", "in_word_list", "correct"],
             case_rows)

    print(f"tested {len(warps)} grids, {len(fp_rows)} absent-word checks")
    for row in summary:
        if row["length"] == "ALL":
            print(f"{row['condition']:>8}: exact={row['found_exact']}/{row['tested']}  "
                  f"tolerant_FP={row['tolerant_false_positives']}/{row['tested']} "
                  f"({row['fp_rate_pct']}%)")
    print(f"real 'found with doubt' cases (clean): {len(case_rows)}")
    print("saved results/t3_tolerant_fp.csv, results/t3_tolerant_summary.csv, "
          "results/t3_tolerant_cases.csv")


if __name__ == "__main__":
    main()
