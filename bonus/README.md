# Isolated Bonus Extensions — Real-Time AR Word Search Solver

**Branch:** `development/bonus-isolated`  
**Baseline Commit:** `d2cbfaf4c48404b59345501a3e4b98ecef13eef6`  
**Isolation Guarantee:** All bonus code, templates, data, demos, tests, experiments, results, and docs live exclusively inside `bonus/`. Zero existing tracked files were modified.

## Environment Setup

Verified using the system Python 3.12 installation (no global packages modified):

```powershell
$PY = "C:\Users\Lenovo\AppData\Local\Programs\Python\Python312\python.exe"
# Installed: Python 3.12.4, opencv-python 5.0.0.93, numpy 2.3.5, pillow 12.1.0, matplotlib 3.11.2, fonttools 4.68.0
```

Run commands with `-B` to prevent writing `__pycache__` into the existing core package directories.

## Running the Original Core App (Unchanged)

```powershell
& $PY -B -m ar_wordsearch --source 0 --words words.txt --mirror
```

## Running the Bonus Modes (Independent Entry Point)

### Bonus B2 — Free-Path Words (Wasla Style)

```powershell
# Live webcam
& $PY -B -m bonus --mode free-path --source 0 --words bonus\data\words_free_path.txt --mirror

# Single image (file-based verification)
& $PY -B -m bonus --mode free-path --single-image --source bonus\demos\scene_b2_tilted.png --words bonus\data\words_free_path.txt --save-out bonus\results\verify_b2_scene_path1.png
```

### Bonus B1 — Arabic Letters Support (28 Isolated Letters, UTF-8)

```powershell
# Live webcam
& $PY -B -m bonus --mode arabic --source 0 --words bonus\data\words_ar.txt --mirror

# Single image (file-based verification)
& $PY -B -m bonus --mode arabic --single-image --source bonus\demos\scene_b1_tilted.png --words bonus\data\words_ar.txt --save-out bonus\results\verify_b1_scene.png
```

### Optional Combined Mode — Arabic Free-Path (B1 + B2)

```powershell
& $PY -B -m bonus --mode arabic-free-path --source 0 --words bonus\data\words_ar_free_path.txt --mirror
```

### Controls

| Key | Action |
|---|---|
| `q` / `Esc` | Quit |
| `Space` | Pause / resume |
| `s` | Save snapshot to `bonus\results\snapshots\` |
| `r` | Reset tracking & recognition |
| `d` | Toggle debug overlay (state, quad, hidden cells, search ms) |
| `n` | Cycle alternative valid paths (B2 / combined modes) |

## Reproducible Tests, Benchmarks & Evaluations

```powershell
# Unit tests
& $PY -B bonus\tests\test_free_path.py
& $PY -B bonus\tests\test_arabic.py

# B2 16x16 x 10 words benchmark
& $PY -B bonus\experiments\bench_free_path.py

# B1 Arabic vs English evaluation (confusion matrices, resolution, blur, missing dots)
& $PY -B bonus\experiments\eval_arabic_vs_english.py

# Regenerate Arabic templates (280 templates from 10 fonts) & printable demos
& $PY -B bonus\arabic\make_templates.py
& $PY -B bonus\experiments\make_demos.py
```

## Printable Demonstration Puzzles

- **B2 Free-Path:** `bonus/demos/puzzle_b2_free_path.png` (words: `bonus/data/words_free_path.txt`, ground truth: `bonus/data/truth_free_path.json`)
- **B1 Arabic (straight 8-dir):** `bonus/demos/puzzle_b1_arabic.png` (words: `bonus/data/words_ar.txt`, ground truth: `bonus/data/truth_ar.json`)
- **B1+B2 Combined:** `bonus/demos/puzzle_b1_b2_arabic_free_path.png` (words: `bonus/data/words_ar_free_path.txt`, ground truth: `bonus/data/truth_ar_free_path.json`)

## Key Results Summary

- **B2 Search Latency (16×16, 10 words, exhaustive):** median **0.726 ms** (typical) / **1.187 ms** (85 total paths) — well under the 66.7 ms 15-FPS frame budget.
- **B1 Recognition (48 px cell, Classical CV only):**
  - Arabic **Seen** (10 fonts): Top-1 **98.2%**, Top-3 **100.0%**, Dot accuracy **90.0%**
  - Arabic **Held-Out** (6 unseen fonts): Top-1 **91.1%**, Top-3 **97.0%**, Dot accuracy **88.1%**
  - English **Held-Out** (6 unseen fonts): Top-1 **95.5%**, Top-3 **100.0%**
  - Minimum reliable cell size (≥90% AR Top-1 & ≥85% dot accuracy): **36 px**
  - Missing-dot stress test: Top-1 **6.7%**, Top-3 **50.0%**

## Academic Compliance

All algorithms strictly use **Classical Computer Vision** (`opencv-python`, `numpy`, standard Python). Zero ML/DL/OCR libraries are imported inside `bonus/`.
- `pillow` and `fonttools` are used *only* for offline font template generation, printable demo generation, and Unicode status-bar text rendering (since OpenCV's Hershey fonts cannot render Arabic Unicode glyphs). They are never used for recognition.
