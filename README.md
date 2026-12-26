# AR Word Search

A classical computer-vision project that turns a printed **Word Search** sheet into an
augmented-reality experience:

1. The camera sees the paper (even tilted, rotated, or at a distance).
2. The system detects the letter grid, flattens it, and counts its rows and columns.
3. It reads the letters, searches for the words from a text file in all 8 directions,
   and draws coloured lines over each found word.
4. It tracks the paper in live video, so the lines stay attached while you move it.

The core application uses only **Python + OpenCV + NumPy** (no deep learning, no
OCR engines). Optional bonus extensions and helper scripts also use Pillow and
Matplotlib, as noted below.

## Project layout

| Path | Contents |
| ---- | -------- |
| `ar_wordsearch\` | Core application package (grid detection, reading, search, tracking, overlay, CLI) and `templates.npz` |
| `experiments\` | Experiment scripts T1–T6, `make_templates.py`, and ground-truth grids in `experiments\Truth\` |
| `tests\` | Core unit tests, T4 robustness scripts (`t44_*`, `t45_*`), and `synth.py` helpers |
| `t6_scratch\` | NumPy-only T6 implementation, tests, and results |
| `bonus\` | Isolated bonus extensions (B1 Arabic, B2 free-path), tests, experiments, demos, docs |
| `snapshots\` | Sample paper snapshots, negative/rejection photos, and screenshots |
| `results\` | Saved experiment outputs (`T1`–`T5`, `t6_live.json`) |
| `words*.txt` | Word lists for the three paper sizes plus decoy lists for T3 |
| `AI_LOG.md` | AI-assistance log (Arabic) for the core project |
| `requirements.txt` | Core runtime dependencies (`opencv-python`, `numpy`) |

---

## 1. Open and set up the project

Open a terminal in the project folder:

```powershell
cd path\to\without-scrshot-vid
```

Create a virtual environment and install the requirements (only needed once):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

All commands below are run from the project root with `.venv\Scripts\python.exe`.

---

## 2. Run the application

### Live webcam

```powershell
.venv\Scripts\python.exe -m ar_wordsearch --source 0 --words words.txt --mirror
```

### Saved video

```powershell
.venv\Scripts\python.exe -m ar_wordsearch --source video.mp4 --words words.txt
```

### Folder of images

```powershell
.venv\Scripts\python.exe -m ar_wordsearch --source snapshots --words words.txt
```

### Options

| Option       | Meaning                                              |
| ------------ | ---------------------------------------------------- |
| `--source`   | Camera number (`0`), video file, or folder of images |
| `--words`    | Word list file, one word per line                    |
| `--mirror`   | Flip the image horizontally (for mirrored webcams)   |
| `--snap-dir` | Folder for saved snapshots (default: `snapshots`)    |

### Keys while the window is open

| Key         | Action                                                |
| ----------- | ----------------------------------------------------- |
| `q` / `Esc` | Quit                                                  |
| `Space`     | Pause / resume                                        |
| `s`         | Save a snapshot to `snapshots\snap_<timestamp>.png`   |
| `r`         | Reset reading and tracking                            |
| `d`         | Toggle debug view (state, grid corners, hidden cells) |

The window shows the camera image with the word lines drawn on it, plus a status
bar and FPS/timing information.

### Word lists

| Paper size | Word list      | Snapshots                                                          |
| ---------- | -------------- | ------------------------------------------------------------------ |
| 10×10      | `words.txt`    | `1798049985198`, `1798050037411`, `1798050068854`, `1798052797032` |
| 8×8        | `words_8.txt`  | `1798052317974`, `1798052388680`, `1798052421109`, `1798052751155` |
| 16×16      | `words_16.txt` | `1798052556981`, `1798052645810`                                   |

`words2.txt` and `words3.txt` are absent/decoy word lists used by the T3
tolerant-search false-positive test (`experiments\t3_tolerant_fp.py`); they are
not paper word lists. The remaining snapshots are negative/rejection images
(`rej*`, `snap_1798061803322.png`) and screenshots.

### How it works (short version)

The app is a state machine with five states:

`SEARCH` → `LOCK` → `READ` → `TRACK` → `LOST`

- **SEARCH**: look for the grid in the frame.
- **LOCK**: keep the grid corners and flatten the grid.
- **READ**: read all letters, search for words, and draw the overlay.
- **TRACK**: follow the paper with optical flow; only re-read when the letters change.
- **LOST**: the paper disappeared; return to SEARCH.

While tracking, an object (hand or pen) covering part of the paper is detected as an
occlusion and the overlay is not drawn on the covered cells.

---

## 3. Experiments

The project has one experiment group per task (T1–T5) plus the optional T6.
Run them in order: **T2 creates the flattened images (`t2_warp_*.png`) that T3 uses.**

Most scripts write into the `results\` root first; organized copies of the final
results are kept in `results\T1\` … `results\T5\`. A few scripts write directly to
their task folder: `t2_demo.py` and `t2_rejection.py` write to `results\T2\`, and
`t4_limits.py` writes to `results\T4\`. The output path for each script is listed
below.

### T1 — Preprocessing and filters

Compare Gaussian, median, and bilateral filters under noise and motion blur, and
compare Otsu vs adaptive thresholding under uneven lighting.

```powershell
.venv\Scripts\python.exe experiments\t1_filters.py results\T2\t2_warp_snap_1798050037411.png experiments\Truth\truth.txt
```

- Writes: `results\t1_filters.csv` and filtered PNGs in `results\`
- Organized copies: `results\T1\8x8\`, `results\T1\10x10\`, `results\T1\16x16\`
  (the filtered PNGs plus per-grid `t1_filters_<grid>.csv`)
- Passing a truth file adds the letter-accuracy column; without it that column is empty.

### T2 — Grid detection, rejection, cells, projections

**Detect grids and save flattened warps:**

```powershell
.venv\Scripts\python.exe experiments\t2_demo.py snapshots
```

- Writes directly to `results\T2\`: `t2_results.csv` (with `H` and `Hinv` matrices),
  `t2_overlay_*.png`, and `t2_warp_*.png`.

**Rejection test (images with no grid must return "no grid"):**

```powershell
.venv\Scripts\python.exe experiments\t2_rejection.py
```

- Uses negative photos `snapshots\rej*` plus positive control snapshots.
- Writes to `results\T2\`: `t2_rejection_results.csv` and `t2_rejection_*.png`.
- Optional: `--synthetic`, `--no-real`, `--no-controls`, or pass your own images.

**Cell centers and neighbours:**

```powershell
.venv\Scripts\python.exe experiments\t2_cells.py snapshots\snap_1798049985198.png
```

- Writes to `results\` root as `t2_cells_<name>.png`; kept copy:
  `results\T2\t2_cells_<name>.png`

**Ink projection profile (how rows/columns are counted):**

```powershell
.venv\Scripts\python.exe experiments\t2_projection.py results\T2\t2_warp_snap_1798049985198.png
```

- Writes to `results\` root as `t2_projection_t2_warp_snap_1798049985198.png`;
  kept copy: `results\T2\t2_projection_t2_warp_snap_1798049985198.png`

### T3 — Letter reading, search, orientation, tolerant search

Run T2 first.

**Main report (confusion matrix, error analysis, holes comparison, filter table):**

```powershell
.venv\Scripts\python.exe experiments\t3_report.py
```

- Writes in `results\`: `t3_confusion.csv`, `t3_confusion.png`, `t3_errors.png`,
  `t3_error_analysis.csv`, `t3_error_analysis.md`, `t3_holes_compare.csv`,
  `t3_filters.csv`
- Organized copies: `results\T3\`

**Reader evaluation with automatic orientation:**

```powershell
.venv\Scripts\python.exe experiments\t3_eval.py
```

- Writes: `results\t3_eval.csv` (accuracy with and without the holes feature).

**Orientation and ambiguous-letter test:**

```powershell
.venv\Scripts\python.exe experiments\t3_orientation.py
```

- Writes in `results\`: `t3_orientation.csv`, `t3_orientation.md`,
  `t3_orientation_ambiguous.csv`, `t3_orientation_ambiguous.png`
- To test specific warps:

```powershell
.venv\Scripts\python.exe experiments\t3_orientation.py results\T2\t2_warp_snap_1798050037411.png --words words.txt
```

**Tolerant-search false-positive test:**

```powershell
.venv\Scripts\python.exe experiments\t3_tolerant_fp.py
```

- Writes in `results\`: `t3_tolerant_fp.csv`, `t3_tolerant_summary.csv`,
  `t3_tolerant_cases.csv`

**Visual reader demo:**

```powershell
.venv\Scripts\python.exe experiments\t3_reader_demo.py snapshots\snap_1798052645810.png
```

- Writes in `results\`: `t3_reader_snap_1798052645810.png` and `.txt`

**Low-confidence cells (5 least certain cells with top-3 candidates):**

```powershell
.venv\Scripts\python.exe experiments\t3_lowconf.py results\T2\t2_warp_snap_1798052645810.png experiments\Truth\truth_16.txt
```

- Writes in `results\`: `t3_lowconf_t2_warp_snap_1798052645810.png`

### T4 — Tracking, limits, and performance

**Limits experiment (smallest cell, rotation, tilt, tracking):**

```powershell
.venv\Scripts\python.exe experiments\t4_limits.py snapshots\snap_1798050037411.png experiments\Truth\truth.txt
```

- The snapshot must be upright and match the truth grid size.
- Tests scaling, in-plane rotation, perspective tilt, and 1°-per-frame tracking.
- Writes: `results\T4\t4_limits_improved_<rows>x<cols>.csv`
- Acceptance criteria used in the CSV: read accuracy ≥ 95%, tracking corner
  RMSE ≤ 5 px.

**Extra T4 robustness scripts:**

```powershell
.venv\Scripts\python.exe tests\t44_tracker_compare.py
.venv\Scripts\python.exe tests\t45_conditions.py
.venv\Scripts\python.exe tests\t45_regression.py
```

- `t44_tracker_compare.py` and `t45_conditions.py` write new timestamped files
  under `results\T4\`.
- `t45_regression.py` writes into the fixed `results\T4\t45_fix\` folder
  (before/after reports, benchmark JSONs, console logs, and baseline copies).

**Pipeline measurements on a video:**

```powershell
.venv\Scripts\python.exe experiments\t4_measure.py video.mp4 words.txt
```

- Prints state percentages and speed, and writes `results\t4_measure.json`
  (organized copy in `results\T4\`).

**Tracker window (camera or video):**

```powershell
.venv\Scripts\python.exe experiments\t4_track.py 0
.venv\Scripts\python.exe experiments\t4_track.py video.mp4
```

### T5 — Reprojection error

Compare tracked corners with fresh grid detections every 10th frame.

```powershell
.venv\Scripts\python.exe experiments\t5_reproj.py video.mp4 words.txt
```

- Writes: `results\t5_reproj.json` (organized copy in `results\T5\`).

### T6 — NumPy-only scratch implementation (optional)

A separate implementation of homography, warping, morphology, connected
components, NCC template matching, and the reader using NumPy only.

**Live app:**

```powershell
# webcam
.venv\Scripts\python.exe -m t6_scratch --source 0 --words words.txt --mirror

# video
.venv\Scripts\python.exe -m t6_scratch --source video.mp4 --words words.txt
```

- Same keys as the main app; the reader is slow (about 1.5–3 s per grid read) and
  only re-reads when the paper moves.
- Saves the last result to `results\t6_live.json`.

**T6 comparison tests:**

```powershell
.venv\Scripts\python.exe t6_scratch\tests\run_t6_tests.py
```

- Writes: `t6_scratch\T6_results\t6_results.json`, `t6_results.csv`, `t6_report.md`
- Exit code `0` means all required checks passed (warnings are allowed).

### Bonus — Arabic support and free-path search (optional, isolated in `bonus/`)

The `bonus\` folder adds two extensions without modifying the core
`ar_wordsearch` package:

- **B1 — Arabic letters:** recognises the 28 isolated Arabic letters, searches all
  8 directions including RTL, and shows a shaped Arabic status bar.
- **B2 — Free-path words:** Trie + backtracking search for bent words with
  polyline overlays; press `n` to cycle between alternative valid paths.
- **Combined mode:** Arabic free-path search (`--mode arabic-free-path`).

**Bonus app commands:**

```powershell
# B2 — English free-path
.venv\Scripts\python.exe -m bonus --mode free-path --source 0 --words bonus\data\words_free_path.txt --mirror

# B1 — Arabic straight paths
.venv\Scripts\python.exe -m bonus --mode arabic --source 0 --words bonus\data\words_ar.txt --mirror

# B1 + B2 — Arabic free-path
.venv\Scripts\python.exe -m bonus --mode arabic-free-path --source 0 --words bonus\data\words_ar_free_path.txt --mirror

# Single-image verification
.venv\Scripts\python.exe -m bonus --mode free-path --single-image --source bonus\demos\scene_b2_tilted.png --words bonus\data\words_free_path.txt --save-out bonus\results\verify_b2_scene_path1.png
```

- The bonus app supports the same keys as the main app plus `n` (cycle
  alternative free-path solutions) and `g` (save diagnostics under
  `bonus\results\`).
- Recognition, tracking, and overlay projection run on the unmirrored frame;
  `--mirror` only flips the display.
- **Extra dependencies:** `pillow` is required for the Arabic status bar and
  demo/script rendering; `matplotlib` is optional for evaluation plots and
  `fonttools` is optional for font glyph-coverage checks. Core app usage still
  needs only `opencv-python` and `numpy`.

  ```powershell
  .venv\Scripts\python.exe -m pip install pillow matplotlib fonttools
  ```

- Arabic templates are already included at `bonus\templates\arabic_templates.npz`
  (derived from 10 fonts; no font files are bundled). Rebuilding with
  `bonus\arabic\make_templates.py` is optional.

**Bonus tests and experiments:**

```powershell
.venv\Scripts\python.exe bonus\tests\test_free_path.py
.venv\Scripts\python.exe bonus\tests\test_arabic.py
.venv\Scripts\python.exe bonus\tests\test_p09_regressions.py

.venv\Scripts\python.exe bonus\experiments\bench_free_path.py
.venv\Scripts\python.exe bonus\experiments\eval_arabic_vs_english.py
.venv\Scripts\python.exe bonus\experiments\diagnose_p09.py
```

- **Results:** `bonus\results\` (benchmarks, evaluation CSVs/plots, verification images).
- **Demos and data:** `bonus\demos\` (printable puzzles and tilted scenes) and
  `bonus\data\` (bonus word lists and ground truths).
- **Documentation:** `bonus\README.md`, `bonus\PROJECT_UNDERSTANDING.md`,
  `bonus\TECHNICAL_EXPLANATION_AR.md`, `bonus\AI_LOG.md`,
  `bonus\IMPLEMENTATION_STATUS.md`, `bonus\FINAL_DELIVERY_REPORT.md`.

---

## 4. Unit tests

Standalone scripts — no pytest needed:

```powershell
.venv\Scripts\python.exe tests\test_reader.py
.venv\Scripts\python.exe tests\test_search.py
.venv\Scripts\python.exe tests\test_grid.py
.venv\Scripts\python.exe tests\test_tracker.py
.venv\Scripts\python.exe tests\test_occlusion.py
```

| Test                | Checks                                                                           |
| ------------------- | -------------------------------------------------------------------------------- |
| `test_reader.py`    | Cell extraction, empty cells, easy letters, top-3 candidates                     |
| `test_search.py`    | 8 directions, crossing/repeated words, tolerant search, alternatives             |
| `test_grid.py`      | Grid sizes/rotations/tilts, rejection, neighbours, scale invariance, real photos |
| `test_tracker.py`   | Tracker support/geometry checks                                                  |
| `test_occlusion.py` | Occlusion masking and stable recognition                                         |

T6 and bonus tests are separate (see above).

---

## 5. Where results live

| Location                 | Contents                                                                                              |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| `results\T1\`            | Filter CSVs and filtered images in per-grid `8x8\`, `10x10\`, `16x16\` subfolders                     |
| `results\T2\`            | Detection CSV, overlays, warps, rejection results, cells/projection images                            |
| `results\T3\`            | Confusion matrix, error analysis, holes comparison, orientation, tolerant-search results, reader demo |
| `results\T4\`            | T4 limit CSVs, condition/tracking experiments, measurement JSON, `t45_fix\` regression outputs        |
| `results\T5\`            | Reprojection JSON                                                                                     |
| `results\t6_live.json`   | Last result read by the T6 live app                                                                   |
| `t6_scratch\T6_results\` | T6 test JSON/CSV/report                                                                               |
| `bonus\results\`         | Bonus B1/B2 benchmark and evaluation files, verification images                                       |
| `bonus\templates\`       | Bundled Arabic templates (`arabic_templates.npz`)                                                     |
| `bonus\demos\`           | Printable bonus puzzles, ground truths, and tilted demo scenes                                        |

---

## 6. Notes

- Python 3.10+ is required (tested with Python 3.13.1).
- Letter templates are already included at `ar_wordsearch\templates.npz`.
  Rebuilding them with `experiments\make_templates.py` is optional and needs
  Pillow + TTF fonts.
- Bonus documentation lives under `bonus\`; the root `README.md` only summarizes
  its commands and folder layout.
- `.gitignore` excludes `.venv/`, `__pycache__/`, and video files (`*.mp4`, etc.).
