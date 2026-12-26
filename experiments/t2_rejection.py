"""T2 rejection experiment: frames without a word-search grid must return "no grid".

The PDF (T2 - Rejection) asks for "no grid" on frames that do not contain a grid
(for example a page of text or an empty surface) instead of assuming a grid.

Usage (from the project root):
  python experiments/t2_rejection.py
      Run the real rejection photos in data/photos/ (files named rej*) + 3 positive
      control snapshots (real word-search photos that must still be detected).
  python experiments/t2_rejection.py my_photo.jpg [more images or folders ...]
      Also run your own images. Every image passed here is expected to be
      rejected (no grid).
  python experiments/t2_rejection.py --synthetic
      Also run the generated synthetic samples (for code checks only; real
      camera photos are the evidence to show).
  python experiments/t2_rejection.py --no-real --no-controls photo.jpg
      Run only the images you passed.

Outputs (in results/T2/):
  t2_rejection_results.csv        one row per image: expected vs actual result
  t2_rejection_<name>.png         overlay drawn by grid.draw_overlay for each image

Real rejection photos live in data/photos/ (rej1.png, rej2.png, ...). Synthetic
samples, only if --synthetic is used, are written to experiments/rejection_cases/.
Exit code: 0 if every image behaves as expected, 1 otherwise.
"""
import argparse
import csv
import os
import string
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid, draw_overlay

TESTS_DIR = os.path.join(ROOT, "tests")
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from synth import make_sheet, render  # noqa: E402  (synthetic sheet renderer used by the tests)

RESULTS_DIR = os.path.join(ROOT, "results", "T2")
CASES_DIR = os.path.join(ROOT, "experiments", "rejection_cases")
REPORT_PATH = os.path.join(RESULTS_DIR, "t2_rejection_results.csv")

# Positive controls: real snapshots that DO contain a grid. They prove that the
# rejection path above is not simply rejecting everything.
CONTROLS = [
    ("snap_1798052388680", 8),
    ("snap_1798050037411", 10),
    ("snap_1798052645810", 16),
]

CSV_HEADER = ["image", "category", "expected_found", "found", "rows", "cols",
              "score", "ms", "reason", "pass", "overlay"]


# ------------------------------------------------------------ negative samples
def _page(width=900, height=1100):
    """A blank sheet of paper (BGR)."""
    return np.full((height, width, 3), (248, 248, 246), np.uint8)


def _put_lines(img, lines, x, y, dy, scale=0.72, thick=2, color=(25, 25, 25)):
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + i * dy), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _sample_blank_surface(rng):
    """Empty desk / table: colour background with soft lighting gradient and sensor noise."""
    surface = np.zeros((720, 1280, 3), np.uint8)
    surface[:] = (70, 120, 170)
    light = np.linspace(-20, 20, 1280, dtype=np.float32)[None, :, None]
    noise = rng.normal(0, 6, surface.shape)
    return np.clip(surface.astype(np.float32) + light + noise, 0, 255).astype(np.uint8)


def _sample_blank_page():
    """A plain blank page lying on the desk (no text, no grid)."""
    return render(_page(), angle=3, tilt=0.08, seed=1)


def _sample_text_page():
    """A page of normal printed text: many lines, no grid frame, no letter lattice."""
    lines = [
        "Introduction to Computer Vision", "",
        "Computer vision is the field of study that enables computers to",
        "understand and interpret visual information from the world around",
        "them. In this course we study classical algorithms that process",
        "images and video without relying on deep neural networks.", "",
        "An image is a two dimensional function of light intensity. Pixels",
        "are the smallest units of a digital image, and each pixel stores a",
        "value that describes brightness or colour at one point in space.", "",
        "Filtering is used to remove noise and prepare images for further",
        "analysis. Gaussian, median and bilateral filters are common choices.",
        "Thresholding separates foreground objects from the background.",
        "Contour detection then extracts the boundaries of those objects.", "",
        "Geometric transformations map points from one plane to another.",
        "A homography is a three by three matrix that describes a projective",
        "transformation between two views of a flat surface. It can be used",
        "to correct perspective distortion and to align images.", "",
        "Feature detection and matching allow us to follow objects across",
        "frames of a video. Optical flow estimates the motion of pixels",
        "between consecutive frames, while tracking maintains the pose of",
        "an object over time even when parts of it are hidden.", "",
        "Good experiments report accuracy, speed and failure cases.",
    ]
    return render(_page_with_lines(lines), angle=-2, tilt=0.06, seed=2)


def _page_with_lines(lines):
    sheet = _page()
    _put_lines(sheet, lines, 70, 90, 40)
    return sheet


def _sample_wordlist_only():
    """Title + word list only (letters exist, but no grid underneath them)."""
    sheet = _page()
    cv2.putText(sheet, "WORD SEARCH", (160, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                (20, 20, 20), 5, cv2.LINE_AA)
    cv2.putText(sheet, "FIND THESE WORDS", (100, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (20, 20, 20), 2, cv2.LINE_AA)
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT"]
    for i, word in enumerate(words):
        cv2.putText(sheet, word, (150 + (i % 3) * 260, 300 + (i // 3) * 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3, cv2.LINE_AA)
    return render(sheet, angle=2, tilt=0.05, seed=3)


def _sample_scattered_letters(rng):
    """Random capital letters scattered over a page: not in rows/columns, no frame."""
    sheet = _page()
    for _ in range(85):
        ch = string.ascii_uppercase[int(rng.integers(26))]
        x, y = int(rng.integers(60, 830)), int(rng.integers(90, 1050))
        cv2.putText(sheet, ch, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    float(rng.uniform(0.8, 1.4)), (20, 20, 20), 2, cv2.LINE_AA)
    return render(sheet, angle=1, tilt=0.04, seed=4)


def _sample_empty_table():
    """A ruled table: grid lines exist but the cells contain no letters."""
    sheet = _page()
    x0, y0, step, n = 100, 150, 70, 10
    for i in range(n + 1):
        cv2.line(sheet, (x0, y0 + i * step), (x0 + n * step, y0 + i * step), (20, 20, 20), 3)
        cv2.line(sheet, (x0 + i * step, y0), (x0 + i * step, y0 + n * step), (20, 20, 20), 3)
    cv2.putText(sheet, "Timetable", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (20, 20, 20), 3, cv2.LINE_AA)
    return render(sheet, angle=1, tilt=0.05, seed=5)


def _sample_tiny_grid_too_far():
    """A real word-search sheet, but far away: cells are too small to read -> reject."""
    return render(make_sheet(10, seed=4), angle=4, tilt=0.05, scale=0.16, seed=6)


def build_negative_samples(out_dir=CASES_DIR):
    """Write the deterministic negative samples to out_dir and return [(path, label)]."""
    os.makedirs(out_dir, exist_ok=True)
    makers = [
        ("blank_surface", "empty surface", lambda rng: _sample_blank_surface(rng)),
        ("blank_page", "blank page", lambda rng: _sample_blank_page()),
        ("text_page", "page of text", lambda rng: _sample_text_page()),
        ("wordlist_only", "word list only", lambda rng: _sample_wordlist_only()),
        ("scattered_letters", "scattered letters", lambda rng: _sample_scattered_letters(rng)),
        ("empty_table", "ruled table, no letters", lambda rng: _sample_empty_table()),
        ("tiny_grid_too_far", "grid too small to read", lambda rng: _sample_tiny_grid_too_far()),
    ]
    samples = []
    for i, (name, note, maker) in enumerate(makers):
        path = os.path.join(out_dir, name + ".png")
        cv2.imwrite(path, maker(np.random.default_rng(100 + i)))
        samples.append((path, f"negative: {note}"))
    return samples


# ------------------------------------------------------------------- running
def expand_paths(items):
    """Accept image files and folders; return image files in a stable order."""
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
    files = []
    for item in items:
        if os.path.isdir(item):
            for root_dir, _, names in os.walk(item):
                files += [os.path.join(root_dir, n) for n in sorted(names)
                          if n.lower().endswith(exts)]
        elif os.path.isfile(item):
            files.append(item)
        else:
            print(f"WARNING: not found, skipped: {item}")
    return files


def real_rejection_photos():
    """Real camera photos of no-grid scenes in data/photos/ (files named rej*)."""
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
    snap_dir = os.path.join(ROOT, "data", "photos")
    if not os.path.isdir(snap_dir):
        return []
    return [os.path.join(snap_dir, n) for n in sorted(os.listdir(snap_dir))
            if n.lower().startswith("rej") and n.lower().endswith(exts)]


def collect_cases(args):
    """Return [(path, category, expected_found, expected_rows)] for this run."""
    cases = []
    if not args.no_real:
        for path in real_rejection_photos():
            cases.append((path, "negative: data/photos/rej*", False, None))
    if args.synthetic:
        for path, category in build_negative_samples():
            cases.append((path, category, False, None))
    for path in expand_paths(args.images):
        cases.append((path, "negative: user image", False, None))
    if not args.no_controls:
        for snap_id, expected_rows in CONTROLS:
            path = os.path.join(ROOT, "data", "photos", snap_id + ".png")
            if os.path.isfile(path):
                cases.append((path, "positive control", True, expected_rows))
            else:
                print(f"WARNING: positive control snapshot missing, skipped: {path}")
    return cases


def run(cases):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows, wrote = [], set()
    for path, category, expected_found, expected_rows in cases:
        image = cv2.imread(path)
        if image is None:
            print(f"WARNING: could not read image, skipped: {path}")
            continue
        result = detect_grid(image)
        name = os.path.splitext(os.path.basename(path))[0]
        base, dup = name, 2
        while name in wrote:                         # never overwrite another case's overlay
            name, dup = f"{base}_{dup}", dup + 1
        wrote.add(name)

        overlay_rel = f"results/T2/t2_rejection_{name}.png"
        cv2.imwrite(os.path.join(ROOT, overlay_rel), draw_overlay(image, result))

        ok = bool(result.found) == expected_found
        if ok and expected_found and expected_rows is not None:
            ok = (result.rows, result.cols) == (expected_rows, expected_rows)
        rows.append({
            "image": os.path.relpath(path, ROOT).replace("\\", "/"),
            "category": category,
            "expected_found": expected_found,
            "found": bool(result.found),
            "rows": result.rows,
            "cols": result.cols,
            "score": round(float(result.score), 3),
            "ms": round(float(result.ms), 1),
            "reason": result.reason,
            "pass": ok,
            "overlay": overlay_rel,
        })
        shape = f"{result.rows}x{result.cols}" if result.found else "-"
        print(f"[{'PASS' if ok else 'FAIL'}] {os.path.basename(path)}  "
              f"expected={'grid' if expected_found else 'no grid'}  got={'grid ' + shape if result.found else 'no grid'}"
              f"  score={result.score:.2f}  ({result.ms:.0f} ms)"
              + (f"  reason={result.reason}" if not result.found else ""))
    return rows


def save(rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    neg = [r for r in rows if not r["expected_found"]]
    pos = [r for r in rows if r["expected_found"]]
    neg_ok = sum(r["pass"] for r in neg)
    pos_ok = sum(r["pass"] for r in pos)
    print()
    print(f"Negative frames rejected (no grid): {neg_ok}/{len(neg)}")
    print(f"Positive controls detected (grid):   {pos_ok}/{len(pos)}")
    failed = [r["image"] for r in rows if not r["pass"]]
    if failed:
        print("Failed: " + ", ".join(failed))
    print(f"Saved {REPORT_PATH}")
    print(f"Saved overlays: results/T2/t2_rejection_<name>.png ({len(rows)} files)")
    return len(failed) == 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*",
                    help="own images/folders that should be rejected (no grid)")
    ap.add_argument("--synthetic", action="store_true",
                    help="also run the generated synthetic negative samples (code check only)")
    ap.add_argument("--no-real", action="store_true",
                    help="do not run the real data/photos/rej* photos")
    ap.add_argument("--no-controls", action="store_true",
                    help="do not run the positive control snapshots")
    args = ap.parse_args(argv)

    cases = collect_cases(args)
    if not cases:
        raise SystemExit("Nothing to run. Add real photos as data/photos/rej*, pass images, "
                         "or use --synthetic.")
    rows = run(cases)
    return 0 if save(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
