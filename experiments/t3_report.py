"""T3 report: confusion matrix, error analysis, holes comparison, filter effect.

Run from the project root:
    python experiments/t3_report.py
    python experiments/t3_report.py image.png truth.txt      (single image)
"""
import csv
import glob
import os
import sys
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LetterReader

RESULTS = os.path.join(ROOT, "results", "T3")
WARPS = os.path.join(ROOT, "results", "T2")
# which saved warp images belong to which paper (snapshot numbers)
PAPERS = {
    "truth_10.txt": ["1798049985198", "1798050037411", "1798050068854", "1798052797032"],
    "truth_8.txt": ["1798052317974", "1798052388680", "1798052421109", "1798052751155"],
    "truth_16.txt": ["1798052556981", "1798052645810"],
}
ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Why each confused pair happens (used in t3_error_analysis.csv / .md).
CAUSES = {
    ("O", "Q"): "closed round shape; Q tail weak/missing after binarization",
    ("D", "O"): "closed loop; D straight left stroke is lost at low resolution",
    ("L", "I"): "thin vertical stroke; L foot is weak after binarization",
    ("L", "Y"): "L foot + junction resembles the lower part of Y",
    ("T", "I"): "top bar of T is faint/thin; the vertical stem dominates",
}


def load():
    if len(sys.argv) >= 3 and not sys.argv[1].startswith("--"):
        image = cv2.imread(sys.argv[1])
        truth = open(sys.argv[2], encoding="utf-8").read().split()
        if image is None:
            return []
        grid = detect_grid(image)
        return [] if not grid.found else [(os.path.basename(sys.argv[1]), grid.warped, truth)]
    data = []
    for truth_file, ids in PAPERS.items():
        truth_path = os.path.join(ROOT, "data", "truth", truth_file)
        if not os.path.isfile(truth_path):
            print("missing truth file:", truth_path)
            continue
        truth = open(truth_path, encoding="utf-8").read().split()
        for i in ids:
            files = sorted(glob.glob(os.path.join(WARPS, f"t2_warp_*{i}*.png")))
            if files:
                img = cv2.imread(files[0], 0)
                if img is not None:
                    data.append((i, img, truth))
                else:
                    print("unreadable warp image:", files[0])
            else:
                print("missing warp image:", i)
    return data


def evaluate(reader, data, change=lambda g: g):
    """Return (matrix, errors, stats).

    errors: (image, row, col, true, read ('?' if unreadable), cell_image, options)
    stats:  per-image dict(cells, correct, misread, unreadable)
    """
    matrix = np.zeros((26, 26), int)
    errors, stats = [], []
    for name, gray, truth in data:
        grid = reader.read_grid(change(gray))
        cells = correct = misread = unreadable = 0
        for r, row in enumerate(truth):
            for c, true in enumerate(row):
                options = grid[r][c] if r < len(grid) and c < len(grid[r]) else []
                read = options[0][0] if options else "?"
                cells += 1
                if read == "?":
                    unreadable += 1
                else:
                    matrix[ABC.index(true), ABC.index(read)] += 1
                    if read == true:
                        correct += 1
                    else:
                        misread += 1
                if read != true:
                    cell = gray[r * 48:r * 48 + 48, c * 48:c * 48 + 48]
                    errors.append((name, r, c, true, read, cell, options))
        stats.append(dict(image=name, cells=cells, correct=correct,
                          misread=misread, unreadable=unreadable))
    return matrix, errors, stats


def accuracy(stats):
    cells = sum(s["cells"] for s in stats)
    return sum(s["correct"] for s in stats) / max(cells, 1)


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


def top_confusions(errors, image=None, k=5):
    c = Counter((t, rd) for (nm, r, col, t, rd, cell, opts) in errors
                if rd != "?" and (image is None or nm == image))
    return "; ".join(f"{a}->{b}({n})" for (a, b), n in c.most_common(k))


def write_error_analysis(errors, stats):
    """Save t3_error_analysis.csv and t3_error_analysis.md."""
    csv_path = os.path.join(RESULTS, "t3_error_analysis.csv")
    md_path = os.path.join(RESULTS, "t3_error_analysis.md")
    rows = []
    for name, r, c, true, read, cell, options in errors:
        top3 = " | ".join(f"{ch}:{val:.3f}" for ch, val in options[:3])
        unreadable = read == "?"
        if unreadable:
            cause = "no letter candidates (unreadable cell)"
        else:
            cause = CAUSES.get((true, read), "other misread")
        rows.append({
            "image": name, "row": r, "col": c, "true_letter": true,
            "read_letter": "" if unreadable else read, "unreadable": unreadable,
            "confidence": "" if not options else round(float(options[0][1]), 3),
            "top3": top3, "cause": cause,
        })
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "row", "col", "true_letter",
                                                "read_letter", "unreadable", "confidence",
                                                "top3", "cause"])
        writer.writeheader()
        writer.writerows(rows)

    total_cells = sum(s["cells"] for s in stats)
    correct = sum(s["correct"] for s in stats)
    misreads = [r for r in rows if not r["unreadable"]]
    unread = [r for r in rows if r["unreadable"]]
    pair_counts = Counter((r["true_letter"], r["read_letter"]) for r in misreads)

    md = ["# T3 error analysis", "",
          f"- Cells read: {total_cells}",
          f"- Correct: {correct} ({100 * correct / max(total_cells, 1):.2f}%)",
          f"- Misread: {len(misreads)}",
          f"- Unreadable (no candidates): {len(unread)}",
          f"- Wrong or unreadable: {len(rows)} / {total_cells} "
          f"({100 * len(rows) / max(total_cells, 1):.2f}%)", "",
          "## Confused pairs (misreads only)", ""]
    for (a, b), n in pair_counts.most_common():
        md.append(f"- `{a}` -> `{b}`: {n}x — {CAUSES.get((a, b), 'other misread')}")
    md += ["", "## Unreadable cells", ""]
    if unread:
        per_image = Counter(r["image"] for r in unread)
        md.append("Cells with no letter candidates (blank/cut-off/noise cells). "
                  "Per image: " + ", ".join(f"{k}: {v}" for k, v in sorted(per_image.items())) + ".")
    else:
        md.append("None.")
    md += ["", "## All wrong / unreadable cells", "",
           "| image | row | col | true | read | confidence | top-3 candidates | cause |",
           "|---|---:|---:|---|---|---:|---|---|"]
    for r in rows:
        md.append(f"| {r['image']} | {r['row']} | {r['col']} | {r['true_letter']} | "
                  f"{r['read_letter'] or '-'} | {r['confidence']} | {r['top3'].replace('|', '/')} | "
                  f"{r['cause']} |")
    md += ["", "## Notes", "",
           "- `O->Q`: the reader sees the round loop and picks Q; the Q tail is the only "
           "difference and it is weak in blurred/low-contrast cells.",
           "- `D->O`: D and O share the closed loop; the straight left stroke of D is thin "
           "after binarization, so the loop dominates the NCC score.",
           "- `L->I`: the foot of L is short; at small cell sizes it disappears and only "
           "the vertical stroke remains (same shape as I).",
           "- `L->Y`: the L foot plus the stem junction looks like the lower half of Y.",
           "- `T->I`: the top bar of T is faint; the vertical stem matches I.",
           "- Possible fixes: the holes feature (`use_holes=True`) is measured in "
           "`t3_holes_compare.csv`; a stronger aspect-ratio/ink-profile feature could "
           "separate L/I/T and O/Q.", ""]
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    return csv_path, md_path


def write_holes_compare(data):
    """Save t3_holes_compare.csv: reader accuracy with and without the holes feature."""
    path = os.path.join(RESULTS, "t3_holes_compare.csv")
    rows = []
    for use_holes in (False, True):
        reader = LetterReader(use_holes=use_holes)
        matrix, errors, stats = evaluate(reader, data)
        for s in stats:
            rows.append({
                "image": s["image"], "use_holes": use_holes, "cells": s["cells"],
                "correct": s["correct"], "misread": s["misread"],
                "unreadable": s["unreadable"],
                "accuracy_pct": round(100 * s["correct"] / max(s["cells"], 1), 2),
                "top_confusions": top_confusions(errors, s["image"]),
            })
        cells = sum(s["cells"] for s in stats)
        correct = sum(s["correct"] for s in stats)
        rows.append({
            "image": "ALL", "use_holes": use_holes, "cells": cells, "correct": correct,
            "misread": sum(s["misread"] for s in stats),
            "unreadable": sum(s["unreadable"] for s in stats),
            "accuracy_pct": round(100 * correct / max(cells, 1), 2),
            "top_confusions": top_confusions(errors),
        })
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "use_holes", "cells", "correct",
                                                "misread", "unreadable", "accuracy_pct",
                                                "top_confusions"])
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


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
    os.makedirs(RESULTS, exist_ok=True)
    data, reader = load(), LetterReader()
    if not data:
        print("No warp images found in results/T2/ (or bad image/truth arguments)")
        return
    matrix, errors, stats = evaluate(reader, data)
    acc = accuracy(stats)
    print(f"{len(data)} images, accuracy {acc:.1%}, errors {len(errors)}")
    draw_matrix(matrix, os.path.join(RESULTS, "t3_confusion.png"))
    np.savetxt(os.path.join(RESULTS, "t3_confusion.csv"), matrix, fmt="%d", delimiter=",",
               header=",".join(ABC), comments="")
    csv_path, md_path = write_error_analysis(errors, stats)
    print("saved", os.path.relpath(csv_path, ROOT), "and", os.path.relpath(md_path, ROOT))

    tiles = []
    for name, r, c, true, read, cell, options in errors[:40]:
        tile = np.full((120, 96), 255, np.uint8)
        tile[:96] = cv2.resize(cell, (96, 96), interpolation=cv2.INTER_CUBIC)
        cv2.putText(tile, f"{true}->{read}", (14, 114), 0, 0.55, 0, 1, cv2.LINE_AA)
        tiles.append(tile)
    if tiles:
        tiles += [np.full((120, 96), 255, np.uint8)] * (-len(tiles) % 8)
        cv2.imwrite(os.path.join(RESULTS, "t3_errors.png"),
                    np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))

    holes_path, holes_rows = write_holes_compare(data)
    for row in holes_rows:
        if row["image"] == "ALL":
            print(f"holes={row['use_holes']}: {row['correct']}/{row['cells']} = "
                  f"{row['accuracy_pct']}%  misread={row['misread']} unreadable={row['unreadable']}")
    print("saved", os.path.relpath(holes_path, ROOT))

    lines = ["damage," + ",".join(FILTERS)]
    for dname, damage in DAMAGE.items():
        accs = [accuracy(evaluate(reader, data, lambda g, f=f, d=damage: f(d(g)))[2])
                for f in FILTERS.values()]
        lines.append(dname + "," + ",".join(f"{a:.3f}" for a in accs))
        print(lines[-1])
    with open(os.path.join(RESULTS, "t3_filters.csv"), "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
