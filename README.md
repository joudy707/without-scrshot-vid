# AR Word Search — How to Run

[العربية](README_AR.md)

Classical computer-vision AR word-search project: detect a printed letter grid,
flatten it, read the letters, find the words, and track the paper in live video.

## Project layout

```text
AI_LOG.md        AI assistance log
ar_wordsearch/   main application (python -m ar_wordsearch)
bonus/           B1 Arabic + B2 free-path extension (python -m bonus)
t6_scratch/      T6 NumPy-only implementation (python -m t6_scratch)
tests/           unit tests + tracker diagnostics (tracker_compare.py,
                 tracker_conditions.py, tracker_regression.py, formerly t44/t45),
                 bonus/ and t6/ subfolders, fixtures/ (frozen baselines)
experiments/     T1-T5 experiment scripts
data/words/      word lists (words_10.txt, words_8.txt, words_16.txt, absent_1/2.txt)
data/photos/     curated input photos (snap_*.png, rej*.png); raw/ = extras
data/truth/      ground-truth grids
snapshots/       runtime output of the `s` key only
results/         T1/ T2/ T3/ T4/ T5/ final outputs, bonus/, t6/, archive/ (old runs)
docs/            course brief, bonus reports, T6 theory, T4.5 diagnosis/fix report
```

### Main modules

| File(s) | Role |
|---|---|
| `ar_wordsearch/app.py` | CLI + live loop (keys `q`/`Esc`, `Space`, `s`, `r`, `d`), HUD |
| `ar_wordsearch/pipeline.py` | Five-state machine `SEARCH → LOCK → READ → TRACK → LOST`, temporal voting, occlusion masking |
| `ar_wordsearch/grid.py` | Grid detection + rejection, corner ordering, perspective warp (`H`/`Hinv`), cell centers/neighbors |
| `ar_wordsearch/reader.py` | Template-matching letter reader (top-3 candidates + confidence), `templates.npz` |
| `ar_wordsearch/search.py` | 8-direction word search, tolerant search, orientation chosen by word count |
| `ar_wordsearch/tracker.py` | Lucas–Kanade + RANSAC homography tracking, visible-support / corner-uncertainty rejection |
| `ar_wordsearch/preprocess.py` | Downscale for detection, image cleaning, binarization |
| `ar_wordsearch/overlay.py`, `timing.py`, `video_source.py` | AR line overlay + status bar; FPS/per-stage timing; one source interface (camera / video file / image folder) |
| `bonus/arabic/` | Arabic B1: body/dot segmentation, two-step classifier, alphabet, UTF-8 word loader, offline template builder |
| `bonus/free_path/` | Free-path B2 engine: prefix Trie + backtracking search |
| `bonus/adapters/pipeline_adapter.py` | `BonusPipeline` subclass of the core pipeline (bonus integration without changing core behavior) |
| `bonus/visualization/`, `bonus/diagnostics.py`, `bonus/app.py` | Free-path/straight overlays + Arabic status bar (Pillow); `g`-key diagnostic bundle; bonus CLI |
| `t6_scratch/` | T6 from-scratch NumPy modules: `homography.py` (DLT/RANSAC), `warp.py`, `morphology.py`, `components.py`, `template_match.py` (NCC), `reader.py` |

## 1. Setup

Requirements: Python 3.10+ (tested with Python 3.13.1), OpenCV, NumPy.

### Linux (bash)

Download/clone, create a virtual environment, and install the dependencies:

```bash
git clone https://github.com/joudy707/without-scrshot-vid.git
cd without-scrshot-vid

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the app and the tests with the activated environment (forward slashes):

```bash
python -m ar_wordsearch --source 0 --words data/words/words_10.txt --mirror
python tests/test_reader.py
python tests/test_search.py
python tests/test_grid.py
python tests/test_tracker.py
python tests/test_occlusion.py
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Everywhere below, commands are shown in PowerShell; on Linux use the activated
`python` and forward slashes (e.g. `data/words/words_10.txt`).

The project already includes the letter templates at `ar_wordsearch/templates.npz`.
Rebuilding them with `experiments\make_templates.py` is optional and needs Pillow + TTF fonts
(not required for normal use).

Optional bonus-only dependencies (not in `requirements.txt`, which stays minimal for the core app):
`Pillow` is required by the bonus Arabic status bar, demos, and template generation;
`matplotlib` and `fonttools` are only used by the bonus evaluation scripts. Install with
`python -m pip install pillow` (add `matplotlib fonttools` for the evaluation scripts).

## 2. Run the main application

Live webcam (camera `0`, 10×10 word list, mirrored webcam image):

```powershell
.venv\Scripts\python.exe -m ar_wordsearch --source 0 --words data\words\words_10.txt --mirror
```

Other sources:

```powershell
# saved video
.venv\Scripts\python.exe -m ar_wordsearch --source video.mp4 --words data\words\words_10.txt

# folder of images
.venv\Scripts\python.exe -m ar_wordsearch --source data\photos --words data\words\words_10.txt
```

Options:

| Option | Meaning |
| --- | --- |
| `--source` | Camera index (`0`), video file (`video.mp4`), or image folder |
| `--words` | Word list file, one word per line |
| `--mirror` | Flip the image horizontally (for webcams that mirror the image) |
| `--snap-dir` | Folder where `s` key snapshots are saved (default: `snapshots`) |

Word lists for the three paper sizes:

| Paper | Word list | Snapshot IDs |
| --- | --- | --- |
| 10×10 | `data\words\words_10.txt` | `1798049985198`, `1798050037411`, `1798050068854`, `1798052797032` |
| 8×8 | `data\words\words_8.txt` | `1798052317974`, `1798052388680`, `1798052421109`, `1798052751155` |
| 16×16 | `data\words\words_16.txt` | `1798052556981`, `1798052645810` |

`data\words\absent_1.txt` and `absent_2.txt` are the absent-word lists used by the T3 tolerant-search test.

Keys while the window is open:

| Key | Action |
| --- | --- |
| `q` / `Esc` | Quit |
| `Space` | Pause / resume |
| `s` | Save a snapshot to `snapshots\snap_<timestamp>.png` |
| `r` | Reset tracking/reading |
| `d` | Toggle debug overlay (state, quad, hidden cells) |

The HUD shows FPS, per-stage timings, state, and the word status bar.

## 3. Experiments

Experiments write their generated outputs to the `results\` root first; move the
files into the matching `results\T1` … `results\T5` folder afterwards. T2 rejection
already writes directly into `results\T2\`.

### T1 — Preprocessing and filters

```powershell
.venv\Scripts\python.exe experiments\t1_filters.py results\T2\t2_warp_snap_1798050037411.png data\truth\truth.txt
```

Tests Gaussian / median / bilateral filters on synthetic noise and motion blur, plus
Otsu vs adaptive thresholding under uneven lighting.

- Writes: `results\t1_filters.csv` + filtered PNGs in `results\` (organized copies in `results\T1\`)
- Use a flattened warp from `results\T2\` with its truth file for the letter-accuracy column.
  A raw snapshot works for PSNR/time, but the letter-accuracy column stays empty.

### T2 — Grid detection, rejection, cells, projections

**Run detection on the photos in `data\photos`** (creates the warps used by T3):

```powershell
.venv\Scripts\python.exe experiments\t2_demo.py data\photos
```

Or on specific files:

```powershell
.venv\Scripts\python.exe experiments\t2_demo.py data\photos\snap_1798050037411.png data\photos\snap_1798052388680.png data\photos\snap_1798052645810.png
```

- Writes: `results\T2\t2_results.csv` (including `H` and `Hinv` columns),
  `results\T2\t2_overlay_*.png`, and `results\T2\t2_warp_*.png`.

**Rejection test** (no-grid photos must return “no grid”):

```powershell
.venv\Scripts\python.exe experiments\t2_rejection.py
```

- By default runs `data\photos\rej*` (negative photos) + 3 real positive-control snapshots.
- Writes: `results\T2\t2_rejection_results.csv` and `results\T2\t2_rejection_*.png`.
- Optional flags: `--synthetic`, `--no-real`, `--no-controls`, or pass your own images/folders
  (any image passed directly is expected to have no grid).

**Cell centers / neighbors:**

```powershell
.venv\Scripts\python.exe experiments\t2_cells.py data\photos\snap_1798049985198.png
```

- Writes: `results\t2_cells_<name>.png`.

**Ink projection profile:**

```powershell
.venv\Scripts\python.exe experiments\t2_projection.py results\T2\t2_warp_snap_1798049985198.png
```

- Writes: `results\t2_projection_t2_warp_snap_1798049985198.png`.

### T3 — Letter reading, search, orientation, tolerant search

Run T2 first so `results\T2\t2_warp_*.png` exists.

All T3 scripts write into the `results\` root first; after running, move the
`t3_*` files into `results\T3\`.

**Main T3 report** (confusion matrix, error analysis, holes comparison, filter table):

```powershell
.venv\Scripts\python.exe experiments\t3_report.py
```

- Writes to `results\`: `t3_confusion.csv`, `t3_confusion.png`, `t3_errors.png`,
  `t3_error_analysis.csv`, `t3_error_analysis.md`,
  `t3_holes_compare.csv`, `t3_filters.csv`.

**Reader evaluation with automatic orientation:**

```powershell
.venv\Scripts\python.exe experiments\t3_eval.py
```

- Writes: `results\t3_eval.csv` (per image, with/without holes).

**Orientation test + ambiguous-letter test:**

```powershell
.venv\Scripts\python.exe experiments\t3_orientation.py
```

- Writes to `results\`: `t3_orientation.csv`, `t3_orientation_ambiguous.csv`,
  `t3_orientation_ambiguous.png`, `t3_orientation.md`.
- To run specific warps with one word list:
  `.venv\Scripts\python.exe experiments\t3_orientation.py results\T2\t2_warp_snap_1798050037411.png --words data\words\words_10.txt`

**Tolerant-search false-positive test:**

```powershell
.venv\Scripts\python.exe experiments\t3_tolerant_fp.py
```

- Writes to `results\`: `t3_tolerant_fp.csv`, `t3_tolerant_summary.csv`, `t3_tolerant_cases.csv`.

**Visual reader demo:**

```powershell
.venv\Scripts\python.exe experiments\t3_reader_demo.py data\photos\snap_1798052645810.png
```

- Writes: `results\t3_reader_snap_1798052645810.png` and `.txt` in `results\` root
  (move to `results\T3\` afterwards).

**Low-confidence cells:**

```powershell
.venv\Scripts\python.exe experiments\t3_lowconf.py results\T2\t2_warp_snap_1798052645810.png data\truth\truth_16.txt
```

- Writes: `results\t3_lowconf_<warp-name>.png` in `results\` root
  (move to `results\T3\` afterwards).

### T4 — Tracking, limits, performance

**Smallest readable cell size / tilt / tracking limits:**

```powershell
.venv\Scripts\python.exe experiments\t4_limits.py data\photos\snap_1798050037411.png data\truth\truth.txt
```

- Snapshot must show an upright grid; truth file must match that grid size.
- Writes: `results\t4_limits.csv` (organized examples in `results\T4\`).

**Pipeline measurements on video:**

```powershell
.venv\Scripts\python.exe experiments\t4_measure.py video.mp4 data\words\words_10.txt
```

- Prints percentage of frames that ran full detection, state percentages, median ms/FPS.
- Writes: `results\t4_measure.json` (organized copy in `results\T4\`).

**Tracker demo (live camera or video):**

```powershell
.venv\Scripts\python.exe experiments\t4_track.py 0
.venv\Scripts\python.exe experiments\t4_track.py video.mp4
```

- Opens the tracker window; `q`/`Esc` quits. Prints frame count, full detections, median ms.

### T5 — Reprojection error

```powershell
.venv\Scripts\python.exe experiments\t5_reproj.py video.mp4 data\words\words_10.txt
```

- Every 10th tracked frame compares tracked corners with a fresh grid detection.
- Writes: `results\t5_reproj.json` (organized copy in `results\T5\`).

### T6 — NumPy-only scratch implementation

T6 is the optional independent implementation using only NumPy for homography,
warping, morphology, connected components, template matching, and the reader.

**Live app:**

```powershell
# webcam
.venv\Scripts\python.exe -m t6_scratch --source 0 --words data\words\words_10.txt --mirror

# saved video
.venv\Scripts\python.exe -m t6_scratch --source video.mp4 --words data\words\words_10.txt
```

- Same keys as the main app: `q`/`Esc`, `Space`, `s`, `r`, `d`.
- The T6 reader is slow (about 1.5–3 s per grid read) and only re-reads when the paper moves.
- Saves the last read result to `results\t6\t6_live.json`.

**T6 tests (compare scratch modules against OpenCV/main reader):**

```powershell
.venv\Scripts\python.exe tests\t6\run_t6_tests.py
```

- Writes: `results\t6\t6_results.json`, `t6_results.csv`, `t6_report.md`.
- Exit code is `0` when nothing failed (warnings are allowed), `1` otherwise.

### Bonus — B1 Arabic letters + B2 free-path words

The bonus extension (`python -m bonus`) adds two optional tasks on top of the core
pipeline. Recognition/tracking always run on the unmirrored frame; `--mirror` only
flips the display.

- **B2 free-path (`bonus/free_path/`)**: words may bend like Wasla puzzles — each next
  letter is any of the 8 neighbors, no cell reused. Prefix-Trie pruning + backtracking
  (exhaustive by default; bounded mode reports `truncated=True`). Results are drawn as
  polylines through cell centers with chevrons and numbered start/end badges; press `n`
  to cycle alternative paths. Occluded cells are masked.
- **B1 Arabic (`bonus/arabic/`)**: all **28 isolated Arabic letters** (`ابتثجحخدذرزسشصضطظعغفقكلمنهوي`),
  UTF-8/UTF-8-BOM word lists in logical Unicode order, search in all 8 directions
  (including RTL). Two-step classical-CV recognition: dot-preserving segmentation
  (body vs dots, faint-dot recovery, above/below ink position) → multi-font body
  template matching (280 templates from 10 system fonts; no font files are shipped)
  → dot/hole/aspect disambiguation with top-3 candidates. Each straight occurrence is
  drawn independently (dashed when uncertain), with a Pillow-rendered Arabic status bar.
- **Combined (`arabic-free-path`)**: Arabic recognition + free-path search together.
- Press `g` during a bonus run to save a diagnostic bundle (raw frame, rectified grid,
  cell crops, body/dot segmentation, voted matrix JSON) under `--diag-dir`.

Run modes (PowerShell shown; on Linux use the activated `python` and `/`):

```powershell
# B2 free-path (English)
.venv\Scripts\python.exe -m bonus --mode free-path --source 0 --words bonus\data\words_free_path.txt

# B1 Arabic
.venv\Scripts\python.exe -m bonus --mode arabic --source 0 --words bonus\data\words_ar.txt

# B1+B2 combined
.venv\Scripts\python.exe -m bonus --mode arabic-free-path --source 0 --words bonus\data\words_ar_free_path.txt
```

Bonus options: `--mode` (required: `free-path` | `arabic` | `arabic-free-path`),
`--words` (required, UTF-8), `--source` (camera index / video / image / folder),
`--mirror` (display only), `--snap-dir` (default `results\bonus\snapshots`),
`--diag-dir` (default `results\bonus`), `--save-diag` (with `--single-image`),
`--single-image`, `--save-out FILE`, `--cycle N` (pre-cycle B2 alternatives),
`--debug` (start with the debug overlay on).

Bonus keys: `q`/`Esc` quit, `Space` pause/resume, `s` save raw snapshot,
`g` diagnostic bundle, `r` reset (incl. B2 path indices), `d` debug overlay,
`n` cycle alternative paths (free-path modes).

Single-image verification (no camera needed):

```powershell
.venv\Scripts\python.exe -m bonus --mode free-path --single-image --source bonus\demos\scene_b2_tilted.png --words bonus\data\words_free_path.txt --save-out results\bonus\verify_b2_scene_path1.png
.venv\Scripts\python.exe -m bonus --mode arabic --single-image --source bonus\demos\scene_b1_tilted.png --words bonus\data\words_ar.txt --save-out results\bonus\verify_b1_p09.png
```

Printable demos (print at 100% on white A4, or show cleanly at high brightness):

| Mode | Puzzle | Word list | Ground truth |
|---|---|---|---|
| B2 free-path | `bonus\demos\puzzle_b2_free_path.png` | `bonus\data\words_free_path.txt` | `bonus\data\truth_free_path.json` |
| B1 Arabic | `bonus\demos\puzzle_b1_arabic.png` | `bonus\data\words_ar.txt` | `bonus\data\truth_ar.json` |
| B1+B2 | `bonus\demos\puzzle_b1_b2_arabic_free_path.png` | `bonus\data\words_ar_free_path.txt` | `bonus\data\truth_ar_free_path.json` |

Tilted synthetic scenes are in `bonus\demos\scene_*.png`; word lists/truths stay in
`bonus\data\` and templates in `bonus\templates\arabic_templates.npz` (loaded by the
bonus package itself). Rebuild templates/demos offline (needs Pillow + system fonts):

```powershell
.venv\Scripts\python.exe bonus\arabic\make_templates.py
.venv\Scripts\python.exe bonus\experiments\make_demos.py
```

Bonus experiments (outputs under `results\bonus\`):

```powershell
.venv\Scripts\python.exe bonus\experiments\bench_free_path.py        # B2 latency: 16x16, 10 words -> b2_benchmark.{csv,json}
.venv\Scripts\python.exe bonus\experiments\eval_arabic_vs_english.py  # B1 confusion/resolution/blur/missing-dot sweeps -> b1_*
.venv\Scripts\python.exe bonus\experiments\diagnose_p09.py           # phone-screen bloom/blur stress + profiling
```

Measured bonus results (details in `results\bonus\` and `docs\bonus\FINAL_DELIVERY_REPORT.md`):
B2 typical exhaustive search ≈0.73 ms median on 16×16/10 words (stress bounded ≈24.9 ms);
B1 synthetic top-1 ≈99.3% seen fonts / 92.3% held-out fonts, minimum reliable cell ≈42 px,
missing-dot stress top-1 drops to ≈11.9% (top-3 ≈74.6%).

Bonus limitations: isolated printed Arabic glyphs only (not connected cursive) —
extreme blur (σ ≥ 2.2) can invent faint dots, and a merged 3-dot `ش` under perspective+
bloom may need tolerant search or temporal voting to be read exactly. Arabic tests
render glyphs with system fonts (Windows Fonts folder; on Linux the Noto Naskh font
if installed, e.g. the `fonts-noto-core` package). Full bonus documentation:
`bonus\README.md` and `docs\bonus\`.

## 4. Unit tests

The tests are standalone scripts (pytest is not required):

```powershell
.venv\Scripts\python.exe tests\test_reader.py
.venv\Scripts\python.exe tests\test_search.py
.venv\Scripts\python.exe tests\test_grid.py
```

- `test_reader.py`: reader cell extraction, empty cell, easy letters, sorted top-3 candidates.
- `test_search.py`: 8 directions, crossing/repeated words, tolerant search with doubt,
  rejecting alternatives in confident cells.
- `test_grid.py`: grid sizes/rotations/tilts, rejection, neighbors/centers, corner ordering,
  scale invariance, tiny-grid rejection, real-photo stability, random sweep.
- `test_tracker.py` / `test_occlusion.py`: visible-support tracking and release,
  temporal occlusion masking.
- `tests\bonus\test_free_path.py`: Trie/backtracking search, no cell reuse, bounded
  truncation reporting, overlay path cycling (11 tests).
- `tests\bonus\test_arabic.py`: 28-letter segmentation/classification, UTF-8/BOM word
  loader, 8-direction search including RTL (9 tests).
- `tests\bonus\test_p09_regressions.py`: diagnostic bundle creation, faint-dot recovery
  under phone-screen bloom/blur, independent straight-path occurrences + occlusion,
  sparse TRACK recheck/replacement detection, `--mirror` ordering (5 tests).
- `tests\t6\run_t6_tests.py`: 8 checks comparing the NumPy-only T6 modules against
  OpenCV (DLT/RANSAC homography, warp, morphology, connected components, NCC) and the
  T6 reader against the main reader; writes `results\t6\` (exit 0 = no failures).

Tracker diagnostics are standalone scripts, not assertions: `tracker_compare.py`
(policy comparison), `tracker_conditions.py` (occlusion/lighting), and
`tracker_regression.py` (before/after vs `tests\fixtures\` baselines; optional
`--benchmark`, `--paired`, `--conditions`, `--previous` modes incl. the 720p benchmark).

Tracker diagnostics (write canonical results under `results\T4\`):

```powershell
.venv\Scripts\python.exe tests\tracker_compare.py      # formerly t44_tracker_compare.py
.venv\Scripts\python.exe tests\tracker_conditions.py    # formerly t45_conditions.py
.venv\Scripts\python.exe tests\tracker_regression.py    # formerly t45_regression.py (--benchmark/--paired/--conditions optional)
```

Bonus and T6 tests:

```powershell
.venv\Scripts\python.exe tests\bonus\test_free_path.py
.venv\Scripts\python.exe tests\bonus\test_p09_regressions.py
.venv\Scripts\python.exe tests\bonus\test_arabic.py
.venv\Scripts\python.exe tests\t6\run_t6_tests.py
```

Or run all five core tests in one PowerShell loop:

```powershell
foreach ($t in "tests\test_reader.py", "tests\test_search.py", "tests\test_grid.py", "tests\test_tracker.py", "tests\test_occlusion.py") {
    .venv\Scripts\python.exe $t
}
```

## 5. Where results live

| Folder / file | Contents |
| --- | --- |
| `results\T1\` | Organized T1 filter CSVs and filtered images |
| `results\T2\` | Detection CSV, overlays, warps, rejection CSV/overlays, projection image |
| `results\T3\` | Confusion matrix, error analysis, holes comparison, filters, orientation, tolerant-search CSVs, reader demo |
| `results\T4\` | T4 limit CSVs, measurement JSON, `tracker_compare.*`, `tracker_conditions.*`, `t45_fix\t44_before_after.*` |
| `results\T5\` | T5 reprojection JSON |
| `results\bonus\` | B1/B2 evaluation CSVs/JSON/PNGs |
| `results\t6\` | T6 test JSON/CSV/report and `t6_live.json` (last T6 live read) |
| `results\archive\` | Superseded timestamped runs (kept for evidence, not canonical) |
| `data\photos\` | Curated input photos; `snapshots\` is runtime `s`-key output only (git-ignored) |

Note: frozen pre-change tracker/pipeline sources used by `tests\tracker_regression.py`
live in `tests\fixtures\`, not in `results\`. Reports live in `docs\`.

## 6. Troubleshooting

- **`No module named ar_wordsearch`** (or `bonus` / `t6_scratch`): run from the project
  root — `python -m ...` resolves packages from the current folder, and relative paths
  like `data\words\...` are root-based. `cd` back to the root first; do not run from
  inside `ar_wordsearch\`.
- **`No module named cv2`**: the virtual environment is not activated or dependencies
  are not installed — activate it and run `python -m pip install -r requirements.txt`.
- **Linux `ImportError: libGL.so.1`** when importing OpenCV: install the GUI libraries
  with `sudo apt install -y libgl1 libglib2.0-0`.
- **Camera does not open**: try another `--source` index (e.g. `1`), or use a saved
  video / the `data\photos` folder as the source instead.
- **Grid/paper not detected**: check framing and lighting, then inspect the detector
  with `experiments\t2_demo.py data\photos`; add `--mirror` if your webcam mirrors.
- **Bonus Arabic mode fails with `ModuleNotFoundError: PIL`**: install Pillow
  (`python -m pip install pillow`); it is only needed by the bonus visualization.
- **T6 live app feels slow**: expected — the NumPy-only reader takes ~1.5–3 s per grid
  read and only re-reads when the paper moves.
