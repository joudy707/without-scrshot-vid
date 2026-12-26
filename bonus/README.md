# Isolated Bonus Extensions — Real-Time AR Word Search Solver

**Course:** Computer Vision — Damascus University, Faculty of Information Engineering, Department of Artificial Intelligence  
**Branch:** `development/bonus-isolated`  
**Baseline Commit:** `d2cbfaf4c48404b59345501a3e4b98ecef13eef6`  
**Isolation Guarantee:** Every file added or modified for this bonus lives exclusively inside `bonus/`. No root files, core `ar_wordsearch/` modules, existing tests, `README.md`, `requirements.txt`, or team-owned assets were modified.

---

## Included Bonus Features (Classical Computer Vision Only)

1. **Bonus B2 — Free-Path Words (Wasla Style)** (`bonus/free_path/`, `bonus/visualization/free_path_overlay.py`)
   - Multi-word **Prefix Trie** with early pruning + **Backtracking DFS** with O(1) flat `bytearray` visited tracking (no cell reuse).
   - 8-neighbor traversal reusing `ar_wordsearch.grid.DIRS8` / `neighbor_map()`.
   - Exhaustive path enumeration by default; explicit bounded mode reports `truncated=True` when hit.
   - Rounded semi-transparent **polylines** passing through cell centers with directional chevrons, numbered start (`1`) and end badges, homography projection, occlusion masking, and **`n` key cycling** between alternative valid paths.
2. **Bonus B1 — Arabic Letters Support** (`bonus/arabic/`, `bonus/visualization/straight_path_overlay.py`, `bonus/visualization/arabic_status.py`)
   - Supports all **28 isolated Arabic letters** (`ابتثجحخدذرزسشصضطظعغفقكلمنهوي`) and UTF-8 / UTF-8 BOM word lists while preserving logical Unicode order and searching all 8 directions (including RTL `(0, -1)`).
   - Two-step Classical CV pipeline: dot-preserving binarization + faint-dot recovery (`_recover_faint_dots`) + merged 2/3-dot bar/peak analysis + column-local above/below ink positioning (`ظ` vs `ج`/`ك`) → multi-font body NCC matching (280 templates from 10 system fonts; 0 font files redistributed) → dot/hole/aspect disambiguation returning Top-3 candidates and confidence scores.
   - `StraightPathOverlay` renders each straight occurrence **independently** (dark separating outline, hue variation for shared-cell duplicates, start ring, directional chevron, dashed styling for uncertain matches, cached low-res occlusion mask).
   - Cached Unicode/Arabic bottom status bar rendered via Pillow with display-only contextual RTL shaping (`cv2.addWeighted`).
3. **Optional Combined Mode — Arabic Free-Path (B1 + B2)** (`--mode arabic-free-path`)
   - Combines Arabic 28-letter two-step recognition with Trie + Backtracking free-path search and `n` key alternative-path cycling.
4. **Isolated Integration & Real-Time Optimization** (`bonus/adapters/pipeline_adapter.py`, `bonus/diagnostics.py`)
   - Subclasses `ar_wordsearch.pipeline.Pipeline` without modifying core code.
   - Batched BLAS GEMM `read_grid()`, sparse 20-cell `TRACK` replacement checks every 45 frames, cached overlay occlusion mask, and cached uint8 status bar.
   - **Correct `--mirror` handling:** recognition, tracking, and overlay projection always execute on the unmirrored camera frame; mirroring is applied only for display afterward.
   - On-demand diagnostic capture via **`g`** key (saves raw frame, rectified grid, cell crops, body/dot segmentation, and voted matrix JSON locally; excluded from Git).

---

## Requirements & Installation

- **Python:** 3.10+ (verified with Python 3.12.4)
- **Core runtime dependencies:** `opencv-python`, `numpy` (same as project root `requirements.txt`)
- **Bonus visualization / offline script dependencies:** `pillow` (required for Arabic status bar rendering & demo/template generation), `matplotlib` (only for evaluation plots), `fonttools` (only for font glyph coverage checks)
- **No prohibited dependencies:** Zero ML, DL, neural network, SVM/kNN, Tesseract, EasyOCR, or ready-made OCR libraries.

```powershell
# Reuse the existing project virtual environment or Python installation
$PY = "C:\Users\Lenovo\AppData\Local\Programs\Python\Python312\python.exe"
# If installing into a venv:
# python -m venv bonus\.venv
# bonus\.venv\Scripts\python.exe -m pip install opencv-python numpy pillow matplotlib
```

Use `-B` when invoking Python to avoid writing `__pycache__` into the existing core package folders.

---

## Launch Commands (PowerShell)

### Original Core Application (Unchanged)
```powershell
& $PY -B -m ar_wordsearch --source 0 --words words.txt --mirror
```

### Bonus B2 — Free-Path (English)
```powershell
& $PY -B -m bonus --mode free-path --source 0 --words bonus\data\words_free_path.txt
```

### Bonus B1 — Arabic Letters Support
```powershell
& $PY -B -m bonus --mode arabic --source 0 --words bonus\data\words_ar.txt
```

### Combined Mode — Arabic Free-Path (B1 + B2)
```powershell
& $PY -B -m bonus --mode arabic-free-path --source 0 --words bonus\data\words_ar_free_path.txt
```

Add `--mirror` for a selfie-mirrored display (recognition remains unmirrored and accurate). Add `--debug` to start with HUD/state diagnostics enabled. For single-image verification:

```powershell
& $PY -B -m bonus --mode free-path --single-image --source bonus\demos\scene_b2_tilted.png --words bonus\data\words_free_path.txt --save-out bonus\results\verify_b2_scene_path1.png
& $PY -B -m bonus --mode arabic --single-image --source bonus\demos\scene_b1_tilted.png --words bonus\data\words_ar.txt --save-out bonus\results\verify_b1_p09.png
```

---

## Keyboard Controls

| Key | Action |
|---|---|
| `q` / `Esc` | Quit and print median FPS |
| `Space` | Pause / resume frame capture |
| `s` | Save raw frame snapshot to `bonus\results\snapshots\` (ignored by Git) |
| `g` | Save on-demand diagnostic bundle to `bonus\results\diag_*` (ignored by Git) |
| `r` | Reset tracking, recognition votes, and B2 path indices |
| `d` | Toggle debug overlay (mode, FSM state, quad, match score, hidden cells, search ms) |
| `n` | Cycle alternative valid paths in `free-path` / `arabic-free-path` modes (`[1/2]` → `[2/2]`) |

---

## Printable Demonstration Puzzles

Print at 100% scale on white A4 paper (or display cleanly at high brightness without glare):

| Mode | Printable Puzzle | Word List | Ground Truth | Highlights |
|---|---|---|---|---|
| **B2 Free-Path** | `bonus/demos/puzzle_b2_free_path.png` | `bonus/data/words_free_path.txt` | `bonus/data/truth_free_path.json` | Bent words, `PATH` (2 paths for `n`), `ABSENT` rejected |
| **B1 Arabic** | `bonus/demos/puzzle_b1_arabic.png` | `bonus/data/words_ar.txt` | `bonus/data/truth_ar.json` | 8-dir incl. RTL, `نور` ×2 occurrences, `غائب` rejected |
| **B1+B2 Combined** | `bonus/demos/puzzle_b1_b2_arabic_free_path.png` | `bonus/data/words_ar_free_path.txt` | `bonus/data/truth_ar_free_path.json` | Bent Arabic words, `قمر` (2 paths for `n`), `غائب` rejected |

---

## Test, Benchmark & Evaluation Commands

```powershell
# Unit & regression tests (25/25 pass)
& $PY -B tests\bonus\test_free_path.py
& $PY -B tests\bonus\test_arabic.py
& $PY -B tests\bonus\test_p09_regressions.py

# B2 16x16 x 10 words benchmark
& $PY -B bonus\experiments\bench_free_path.py

# B1 Arabic vs English evaluation (confusion matrices, resolution, blur, missing dots)
& $PY -B bonus\experiments\eval_arabic_vs_english.py

# Optional: rebuild templates / demos / phone-screen stress diagnostics
& $PY -B bonus\arabic\make_templates.py
& $PY -B bonus\experiments\make_demos.py
& $PY -B bonus\experiments\diagnose_p09.py
```

---

## Measured Results Summary

- **B2 Search Latency (16×16, 10 words, `results/bonus/b2_benchmark.{csv,json}`):**
  - Typical exhaustive: **0.726 ms** median (16 paths, 169 nodes, well under the 66.7 ms 15-FPS budget).
  - Bent + extra copies exhaustive: **1.187 ms** median (85 paths, 414 nodes).
  - All-`A` stress (explicit bounded mode): **24.888 ms** median (`truncated=True`).
- **B1 Synthetic Evaluation (48 px cell, `results/bonus/b1_*`):**
  - Arabic **Seen** (10 fonts): Top-1 **99.3%**, Top-3 **99.6%**, Dot Acc **90.4%**.
  - Arabic **Held-Out** (6 unseen fonts): Top-1 **92.3%**, Top-3 **97.0%**, Dot Acc **88.7%**.
  - English **Held-Out** (6 unseen fonts): Top-1 **95.5%**, Top-3 **100.0%**.
  - Missing-dot stress test: Top-1 **11.9%**, Top-3 **74.6%**.
  - Min reliable cell size (≥90% AR Top-1 & ≥85% dot acc): **42 px**.
- **Real Webcam Testing (Phone Screen, 1280×720, P09/P10):**
  - **B2 live webcam:** 7/7 words found, `ABSENT` rejected, **17.2 FPS**, tracking match 0.99, search 1.1 ms, `PATH [1/2]` verified.
  - **B1 live webcam (pre-P10):** **20.3–23.3 FPS**, tracking match 0.99, `StraightPathOverlay` ~5–8 ms, 7/8 exact words (`صقر` missed, `قلم` unstable, `غائب` rejected).
  - **B1 captured diagnostics re-evaluated with P10:** **99/100 exact cells**, **8/8 words found (`7 exact + 1 doubt`)** (`قلم` exact, `صقر` exact, `شمس` doubt, `غائب` rejected) across all 3 captured diagnostic frames.
  - **Phone-screen stress suite (`diagnose_p09.py`):** `tilted_phone_bloom` **97/100 (`6e+1d/8`)**, `webcam_phone_combo` **96/100 (`4e+2d/8`)**, `phone_bloom_gamma_0.65` **100/100 (`8e+0d/8`)**, **0 false positives** across all 13 scenarios.

---

## Known Limitations

- **Isolated Arabic glyphs only:** B1 recognizes isolated printed Arabic letters, not connected cursive script.
- **Extreme defocus blur (`sigma ≥ 2.2`):** Softer faint-dot recovery may introduce false dots on `و` (`و→ز`), dropping synthetic cell accuracy from 93% to 87% even while words found increases.
- **Merged 3-dot `ش` under perspective + bloom:** On single frames, `ش` (`r2_c7`) can rank #2 behind `ض`, requiring tolerant search (`doubt=True`) or 3-frame temporal voting to promote to exact.
- **Final live webcam pass pending:** P10 was validated on real captured diagnostic frames, phone-screen stress tests, unseen fonts, and automated regression suites; one final live webcam run is recommended after pulling.
- **Bundled fonts:** Zero `.ttf`/`.otf` font files are redistributed; `bonus/templates/arabic_templates.npz` contains only derived 32×32 binarized NumPy raster arrays.

## Additional Documentation

- `docs/bonus/PROJECT_UNDERSTANDING.md` — architecture & core integration contracts
- `docs/bonus/TECHNICAL_EXPLANATION_AR.md` — detailed Arabic technical guide + discussion Q&A
- `AI_LOG.md` (project root) — documented AI assistance, accepted & rejected decisions
- `docs/bonus/FINAL_DELIVERY_REPORT.md` — structured delivery checklist & evidence summary

> **Post-restructure layout:** the bonus package code, `data/`, `demos/`, and
> `templates/` remain in `bonus/`; its tests live in `tests/bonus/`, its results in
> `results/bonus/`, and its reports in `docs/bonus/` (see root `README.md` /
> `README_AR.md`, which now cover the bonus in full).
