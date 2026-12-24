# AR Word Search — How to Run

Classical computer-vision AR word-search project: detect a printed letter grid,
flatten it, read the letters, find the words, and track the paper in live video.

Run all commands from the project root:

```powershell
cd D:\project\cv_last\without-scrshot-vid
```

## 1. Setup

Requirements: Python 3.10+ (tested with Python 3.13.1), OpenCV, NumPy.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The project already includes the letter templates at `ar_wordsearch/templates.npz`.
Rebuilding them with `experiments\make_templates.py` is optional and needs Pillow + TTF fonts
(not required for normal use).

## 2. Run the main application

Live webcam (camera `0`, 10×10 word list, mirrored webcam image):

```powershell
.venv\Scripts\python.exe -m ar_wordsearch --source 0 --words words.txt --mirror
```

Other sources:

```powershell
# saved video
.venv\Scripts\python.exe -m ar_wordsearch --source video.mp4 --words words.txt

# folder of images
.venv\Scripts\python.exe -m ar_wordsearch --source snapshots --words words.txt
```

Options:

| Option | Meaning |
|---|---|
| `--source` | Camera index (`0`), video file (`video.mp4`), or image folder |
| `--words` | Word list file, one word per line |
| `--mirror` | Flip the image horizontally (for webcams that mirror the image) |
| `--snap-dir` | Folder where `s` key snapshots are saved (default: `snapshots`) |

Word lists for the three paper sizes:

| Paper | Word list | Snapshot IDs |
|---|---|---|
| 10×10 | `words.txt` | `1798049985198`, `1798050037411`, `1798050068854`, `1798052797032` |
| 8×8 | `words_8.txt` | `1798052317974`, `1798052388680`, `1798052421109`, `1798052751155` |
| 16×16 | `words_16.txt` | `1798052556981`, `1798052645810` |

`words2.txt` and `words3.txt` are the absent-word lists used by the T3 tolerant-search test.

Keys while the window is open:

| Key | Action |
|---|---|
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
.venv\Scripts\python.exe experiments\t1_filters.py results\T2\t2_warp_snap_1798050037411.png experiments\Truth\truth.txt
```

Tests Gaussian / median / bilateral filters on synthetic noise and motion blur, plus
Otsu vs adaptive thresholding under uneven lighting.

- Writes: `results\t1_filters.csv` + filtered PNGs in `results\` (organized copies in `results\T1\`)
- Use a flattened warp from `results\T2\` with its truth file for the letter-accuracy column.
  A raw snapshot works for PSNR/time, but the letter-accuracy column stays empty.

### T2 — Grid detection, rejection, cells, projections

**Run detection on snapshots** (creates the warps used by T3):

```powershell
.venv\Scripts\python.exe experiments\t2_demo.py snapshots
```

Or on specific files:

```powershell
.venv\Scripts\python.exe experiments\t2_demo.py snapshots\snap_1798050037411.png snapshots\snap_1798052388680.png snapshots\snap_1798052645810.png
```

- Writes: `results\t2_results.csv`, `results\t2_overlay_*.png`, `results\t2_warp_*.png`
  in `results\` root (organized copies in `results\T2\`).

**Rejection test** (no-grid photos must return “no grid”):

```powershell
.venv\Scripts\python.exe experiments\t2_rejection.py
```

- By default runs `snapshots\rej*` (negative photos) + 3 real positive-control snapshots.
- Writes: `results\T2\t2_rejection_results.csv` and `results\T2\t2_rejection_*.png`.
- Optional flags: `--synthetic`, `--no-real`, `--no-controls`, or pass your own images/folders
  (any image passed directly is expected to have no grid).

**Cell centers / neighbors:**

```powershell
.venv\Scripts\python.exe experiments\t2_cells.py snapshots\snap_1798049985198.png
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
  `.venv\Scripts\python.exe experiments\t3_orientation.py results\T2\t2_warp_snap_1798050037411.png --words words.txt`

**Tolerant-search false-positive test:**

```powershell
.venv\Scripts\python.exe experiments\t3_tolerant_fp.py
```

- Writes to `results\`: `t3_tolerant_fp.csv`, `t3_tolerant_summary.csv`, `t3_tolerant_cases.csv`.

**Visual reader demo:**

```powershell
.venv\Scripts\python.exe experiments\t3_reader_demo.py snapshots\snap_1798052645810.png
```

- Writes: `results\t3_reader_snap_1798052645810.png` and `.txt` in `results\` root
  (move to `results\T3\` afterwards).

**Low-confidence cells:**

```powershell
.venv\Scripts\python.exe experiments\t3_lowconf.py results\T2\t2_warp_snap_1798052645810.png experiments\Truth\truth_16.txt
```

- Writes: `results\t3_lowconf_<warp-name>.png` in `results\` root
  (move to `results\T3\` afterwards).

### T4 — Tracking, limits, performance

**Smallest readable cell size / tilt / tracking limits:**

```powershell
.venv\Scripts\python.exe experiments\t4_limits.py snapshots\snap_1798050037411.png experiments\Truth\truth.txt
```

- Snapshot must show an upright grid; truth file must match that grid size.
- Writes: `results\t4_limits.csv` (organized examples in `results\T4\`).

**Pipeline measurements on video:**

```powershell
.venv\Scripts\python.exe experiments\t4_measure.py video.mp4 words.txt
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
.venv\Scripts\python.exe experiments\t5_reproj.py video.mp4 words.txt
```

- Every 10th tracked frame compares tracked corners with a fresh grid detection.
- Writes: `results\t5_reproj.json` (organized copy in `results\T5\`).

### T6 — NumPy-only scratch implementation

T6 is the optional independent implementation using only NumPy for homography,
warping, morphology, connected components, template matching, and the reader.

**Live app:**

```powershell
# webcam
.venv\Scripts\python.exe -m t6_scratch --source 0 --words words.txt --mirror

# saved video
.venv\Scripts\python.exe -m t6_scratch --source video.mp4 --words words.txt
```

- Same keys as the main app: `q`/`Esc`, `Space`, `s`, `r`, `d`.
- The T6 reader is slow (about 1.5–3 s per grid read) and only re-reads when the paper moves.
- Saves the last read result to `results\t6_live.json`.

**T6 tests (compare scratch modules against OpenCV/main reader):**

```powershell
.venv\Scripts\python.exe t6_scratch\tests\run_t6_tests.py
```

- Writes: `t6_scratch\T6_results\t6_results.json`, `t6_results.csv`, `t6_report.md`.
- Exit code is `0` when nothing failed (warnings are allowed), `1` otherwise.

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

Or run all three in one PowerShell loop:

```powershell
foreach ($t in "tests\test_reader.py", "tests\test_search.py", "tests\test_grid.py") {
    .venv\Scripts\python.exe $t
}
```

T6 tests are separate: see the command in the T6 section above.

## 5. Where results live

| Folder / file | Contents |
|---|---|
| `results\T1\` | Organized T1 filter CSVs and filtered images |
| `results\T2\` | Detection CSV, overlays, warps, rejection CSV/overlays, projection image |
| `results\T3\` | Confusion matrix, error analysis, holes comparison, filters, orientation, tolerant-search CSVs, reader demo |
| `results\T4\` | T4 limit CSVs and measurement JSON |
| `results\T5\` | T5 reprojection JSON |
| `t6_scratch\T6_results\` | T6 test JSON/CSV/report |
| `results\t6_live.json` | Last result read by the T6 live app |

Note: `.gitignore` ignores `results/*`, `snapshots/*`, and image files. Use `git add -f`
or adjust `.gitignore` if generated outputs/snapshots need to be committed.
