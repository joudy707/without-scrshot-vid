# Project Understanding — Real-Time AR Word Search Solver

**Workspace:** `C:\Dev\ar-wordsearch-bonus`  
**Branch:** `development/bonus-isolated`  
**Baseline Commit:** `d2cbfaf4c48404b59345501a3e4b98ecef13eef6`  
**Python Runtime:** `C:\Users\Lenovo\AppData\Local\Programs\Python\Python312\python.exe` (Python 3.12.4, OpenCV 5.0.0.93, NumPy 2.3.5, Pillow 12.1.0, fontTools 4.68.0)

## 1. Existing Architecture & Processing Pipeline

```mermaid
flowchart LR
    V["VideoSource\n(video_source.py)"] --> P["Pipeline.process(frame)\n(pipeline.py)"]
    P -->|"SEARCH / LOCK"| G["detect_grid(frame)\n(grid.py)"]
    G -->|"GridResult (quad, H, Hinv,\nrows, cols, warped)"| T["Tracker (LK + RANSAC H)\n(tracker.py)"]
    P -->|"TRACK"| T
    P -->|"READ (sliced generator,\n3-frame voting, 4 rotations)"| R["LetterReader\n(reader.py)"]
    R -->|"cands[r][c] = [(ch, conf), ...] x3"| S["search_all(cands, words)\n(search.py)"]
    S -->|"found[word] dict"| O["Overlay + status_bar\n(overlay.py)"]
    T -->|"draw_quad"| O
    P -->|"free_cells() sub-cell NCC"| O
```

## 2. Module Responsibilities & Integration Contracts

| Module | Key Symbol | Input Contract | Output Contract | Reuse Strategy for Bonus |
|---|---|---|---|---|
| `ar_wordsearch.video_source` | `VideoSource(source, size=(1280, 720))` | Camera index (`int` or digit `str`), video file, or image directory | `.read() -> (ok, frame_bgr)`, `.release()` | Direct import |
| `ar_wordsearch.timing` | `StageTimer`, `FPSCounter` | Stage name context manager / `.tick()` | `.ms`, `.fps`, `.median_fps` | Direct import |
| `ar_wordsearch.grid` | `DIRS8`, `GridResult`, `detect_grid(frame, ...)` | BGR or gray image | `GridResult(found, score, rows, cols, cell_px, quad, H, Hinv, warped, centers_warp, centers_img, neighbor_map())` | Direct import for B2; **isolated adapter** for B1 (since `_canonical_letter_rotation` uses English `LetterReader`, which may mis-orient Arabic cells, though geometry/row/col estimation is language-agnostic) |
| `ar_wordsearch.reader` | `LetterReader`, `remove_background(gray)`, `normalize(mask)` | `cell` gray patch `(H, W)` (`>=12x12`) | `[(letter, conf), ...]` up to top-3, sorted descending by NCC cosine similarity | Direct import for B2 & `remove_background` for B1; **new `bonus/arabic/` reader** for B1 |
| `ar_wordsearch.search` | `search_all(cands, words)`, `find_word`, `low_cells` | `cands[r][c] = [(ch, conf), ...]`, `words: list[str]` | `{word: {"word", "start", "dir", "cells", "doubt", "key", "all"} or None}` | Direct import for B1 straight-line 8-dir search (it is character-agnostic!); **new `bonus/free_path/` Trie+Backtracking engine** for B2 |
| `ar_wordsearch.tracker` | `Tracker` | `start(gray, quad)`, `update(gray)` | `quad (4,2) float32` or `None`, `.misses`, `.error`, `.quality` | Direct import via `Pipeline` or isolated bonus pipeline |
| `ar_wordsearch.pipeline` | `Pipeline(reader, words)`, `CELL=48`, `SUB=2` | `reader` with `.read_cell(cell)`, `words` | Manages `SEARCH -> LOCK -> READ -> TRACK -> LOST`, `.size`, `.k`, `.matrix`, `.found`, `.draw_quad`, `.free_cells()` | **Important limitation:** `Pipeline._finish()` and `_job()` hardcode `from .search import search_all`. For B2 (free-path) and B1 (Arabic 4-rotation orientation + UTF-8), we will create an **isolated `bonus/adapters/pipeline_adapter.py`** subclassing or wrapping `Pipeline` without modifying core files. |
| `ar_wordsearch.overlay` | `Overlay`, `status_bar`, `to_grid_cell`, `word_color`, `ALPHA` | `found`, `words`, `rows`, `cols`, `k`, `quad`, `free` | Renders colored semi-transparent overlays warped by `getPerspectiveTransform` | Reuse `to_grid_cell`, `word_color`, `PALETTE`, `ALPHA`; create **isolated `bonus/visualization/`** for B2 polylines with start/end markers + path cycling and B1 Arabic status bar rendering (OpenCV `putText` cannot render Arabic glyphs!) |
| `ar_wordsearch.app` | `load_words`, `put_text`, `draw_hud` | Word file path / frame | `list[str]` (Note: `load_words` uses `encoding="utf-8"` with `.upper()`, no `utf-8-sig` BOM handling) | Reuse `put_text`, `draw_hud`; add isolated UTF-8/BOM loader in `bonus/arabic/word_loader.py` |

## 3. Core Task Status (Discovered from Code & Existing Results)

*Note: Core tasks T1–T6 are NOT modified during this assignment.*

| Task | Status | Evidence |
|---|---|---|
| T1 — Video Pipeline & Preprocessing | Implemented | `video_source.py`, `timing.py`, `preprocess.py`, `app.py`, `experiments/t1_filters.py`, `results/T1/` |
| T2 — Grid Detection & Perspective Transform | Implemented | `grid.py` (680 lines: contour quads + lattice line-fit fallback + scale normalization + subpixel corner refine + projection-profile axis fitting + `neighbor_map()`), `tests/test_grid.py`, `results/T2/` |
| T3 — Letter Recognition & Word Search | Implemented | `reader.py` (CC + 32x32 normalized NCC template matching, 6 fonts in `templates.npz`, R/D heuristics), `search.py` (8-dir exact + tolerant low-conf search), `tests/test_reader.py`, `tests/test_search.py`, `results/T3/` |
| T4 — Tracking & Robustness | Implemented | `tracker.py` (LK fwd-bwd + RANSAC H + spatial support/uncertainty checks + raw/normalized fallback), `pipeline.py` (5-state machine, sliced reading, 3-read voting, Laplacian sharpness gate, replacement detection, sub-cell occlusion NCC), `results/T4/t4_measure.json` (0.2% full detect, 54.6 median FPS on 1047-frame video) |
| T5 — AR Projection & Integration | Implemented | `overlay.py` (cached premultiplied alpha overlay, occlusion mask erosion/blur, inverse perspective warp, status bar), `app.py`, `results/T5/t5_reproj.json` (2.02 px mean, 2.05 px median) |
| T6 — Optional Make-up (NumPy-only) | Implemented (separate) | `t6_scratch/` + `t6_scratch/T6_results/t6_report.md` (7 PASS, 1 WARN on warp loops, 0 FAIL) |

## 4. Key Integration Risks & Mitigations

1. **Core `Pipeline` hardcodes `search_all`:** Handled via isolated adapter (`bonus/adapters/pipeline_adapter.py`) with pluggable `search_fn` and optional Arabic-aware rotation scoring.
2. **Core `grid.py` `_canonical_letter_rotation` uses English `LetterReader`:** On Arabic grids, English template confidence is arbitrary — harmless for geometry because `detect_grid` still finds the exact quad/rows/cols/H, and our B1 pipeline tests all 4 rotations (`k = 0..3`) with the Arabic reader + search word count!
3. **Core `overlay.py` draws straight lines (`pts[0]` to `pts[-1]`) and uses `cv2.putText` (ASCII only):**
   - For B2: `bonus/visualization/free_path_overlay.py` draws full multi-segment polylines through every cell center in traversal order with numbered start/end badges + direction arrows and supports `n` key cycling.
   - For B1: `bonus/visualization/arabic_status.py` renders Arabic words properly using Pillow (if available) for display in the status bar with fallback indicators so no `????` tofu appears.
4. **Arabic dot preservation:** B1 segmentation must NOT apply aggressive morphological opening/closing or area-ratio thresholds like core `reader._pick()` (`0.15 * main_area`), which would discard Arabic dots! We will explicitly separate the main body component from dot components by relative area, compactness, and centroid offset above/below the body.
5. **Logical Unicode order & RTL:** Target words in UTF-8 are kept in logical reading order (index 0 = first letter spoken/written, which appears rightmost in horizontal RTL text). All 8 search directions `(dr, dc)` are checked so RTL `(0, -1)` and every other direction are naturally found.
6. **Bytecode pollution:** Run Python with `-B` (no `__pycache__` written to `ar_wordsearch/` or `tests/`).
