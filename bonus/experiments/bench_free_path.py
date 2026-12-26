"""Reproducible Bonus B2 performance benchmark on 16x16 grids with 10 words.

Outputs:
    results/bonus/b2_benchmark.csv
    results/bonus/b2_benchmark.json
"""
import csv
import json
import os
import string
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from bonus.free_path import find_free_paths_exact, search_free_path_all

FRAME_BUDGET_MS = 1000.0 / 15.0  # 66.67 ms at 15 FPS
TEN_WORDS = [
    "CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER",
    "VISION", "MATRIX", "SEARCH", "VECTOR", "PYTHON",
]


def _make_grid_with_paths(n, words, seed=0, extra_copies=0):
    rng = np.random.default_rng(seed)
    letters = list(string.ascii_uppercase)
    grid = [[letters[int(rng.integers(26))] for _ in range(n)] for _ in range(n)]
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    placed = {}
    for w in words:
        copies_to_place = 1 + extra_copies
        for _copy in range(copies_to_place):
            for _attempt in range(300):
                r, c = int(rng.integers(n)), int(rng.integers(n))
                path = [(r, c)]
                used = {(r, c)}
                ok = True
                for _i in range(len(w) - 1):
                    cands = [
                        (r + dr, c + dc) for dr, dc in dirs
                        if 0 <= r + dr < n and 0 <= c + dc < n and (r + dr, c + dc) not in used
                    ]
                    if not cands:
                        ok = False
                        break
                    nr, nc = cands[int(rng.integers(len(cands)))]
                    path.append((nr, nc))
                    used.add((nr, nc))
                    r, c = nr, nc
                if ok:
                    # Check no conflict with already placed letters
                    if all(grid[rr][cc] == w[i] or (rr, cc) not in {p for ps in placed.values() for p in ps}
                           for i, (rr, cc) in enumerate(path)):
                        for i, (rr, cc) in enumerate(path):
                            grid[rr][cc] = w[i]
                        placed.setdefault(w, []).extend(path)
                        break
    return [[[(ch, 0.95)] for ch in row] for row in grid]


def _make_multipath_grid(n=16):
    # Create a 16x16 grid with normal background + a small dense multi-path cluster
    cands = _make_grid_with_paths(n, TEN_WORDS, seed=42)
    # Plant multiple crossing paths for "PYTHON" and "MATRIX" in a 4x4 pocket
    pocket = [
        ["P", "Y", "T", "H"],
        ["Y", "T", "H", "O"],
        ["T", "H", "O", "N"],
        ["H", "O", "N", "X"],
    ]
    for r in range(4):
        for c in range(4):
            cands[r][c] = [(pocket[r][c], 0.95)]
    return cands


def _run_case(name, cands, words, mode="exhaustive", repeats=25, **kwargs):
    times = []
    stats_last = None
    found_last = None
    for _ in range(repeats):
        found_last, stats_last = search_free_path_all(
            cands, words, tolerant=False, return_meta=True, **kwargs
        )
        times.append(stats_last.elapsed_ms)
    arr = np.array(times, dtype=np.float64)
    found_words = sum(1 for v in found_last.values() if v is not None)
    row = {
        "scenario": name,
        "grid_size": f"{len(cands)}x{len(cands[0])}",
        "word_count": len(words),
        "mode": stats_last.mode,
        "words_found": found_words,
        "total_paths": stats_last.total_paths_found,
        "nodes_visited": stats_last.nodes_visited,
        "truncated": bool(stats_last.truncated_words),
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
        "within_15fps_budget": bool(np.median(arr) <= FRAME_BUDGET_MS),
    }
    return row


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "bonus")
    os.makedirs(out_dir, exist_ok=True)

    cases = [
        ("typical_10words_exhaustive", _make_grid_with_paths(16, TEN_WORDS, seed=7), TEN_WORDS, 30, {}),
        ("bent_words_extra_copies_exhaustive", _make_grid_with_paths(16, TEN_WORDS, seed=11, extra_copies=2), TEN_WORDS, 30, {}),
        ("multi_path_pocket_exhaustive", _make_multipath_grid(16), TEN_WORDS, 25, {}),
        ("absent_words_exhaustive", _make_grid_with_paths(16, [], seed=99),
         ["QWERTY", "ZXCVBN", "ASDFGH", "JKLPOI", "MNBVCX",
          "POIUYT", "LKJHGF", "TREWQZ", "PLOKIJ", "MKOIJN"], 30, {}),
        ("repeated_char_stress_bounded", [[[('A', 0.95)] for _ in range(16)] for _ in range(16)],
         ["AAAAAAAA"], 5, {"max_paths_per_word": 200, "max_nodes": 50000}),
        ("repeated_char_2words_bounded", [[[('A', 0.95)] for _ in range(16)] for _ in range(16)],
         ["AAAAAA", "AAAAAAAA"], 5, {"max_paths_per_word": 200, "max_nodes": 50000}),
    ]

    rows = []
    for name, cands, words, reps, kw in cases:
        row = _run_case(name, cands, words, repeats=reps, **kw)
        rows.append(row)
        print(f"{row['scenario']:38s} med={row['median_ms']:7.3f}ms  p95={row['p95_ms']:7.3f}ms  "
              f"found={row['words_found']:2d}/{row['word_count']:2d}  paths={row['total_paths']:4d}  "
              f"nodes={row['nodes_visited']:6d}  trunc={row['truncated']}  <=66.7ms={row['within_15fps_budget']}")

    csv_path = os.path.join(out_dir, "b2_benchmark.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path = os.path.join(out_dir, "b2_benchmark.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "frame_budget_15fps_ms": round(FRAME_BUDGET_MS, 3),
            "note": "Exhaustive mode never truncates. Repeated-char stress uses explicit bounded mode with truncated=True.",
            "results": rows,
        }, f, indent=2)
    print("Saved:", csv_path, json_path)


if __name__ == "__main__":
    main()
