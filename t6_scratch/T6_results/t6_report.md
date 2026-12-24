# T6 Test Results

- Generated (UTC): 2026-12-24T12:10:40+00:00
- Environment: Python 3.13.1, NumPy 2.5.5, OpenCV 5.1.0
- Summary: **7 PASS, 1 WARN, 0 FAIL**
- Run: `.venv\Scripts\python.exe t6_scratch\tests\run_t6_tests.py`

| Test | Status | Time (ms) | Key result | Tolerance |
|---|---|---:|---|---|
| `numpy_only_and_theory` | WARN | 23.2 | NumPy-only modules and THEORY.md OK, but inverse_warp_bilinear has 2 loop(s) (T6.2 requires NumPy vectorization without pixel loops) | 5 module files must import/call NumPy only; THEORY.md present (>=100 words, >=4 questions); T6.2 warp pixel loops should be 0 (reported as WARN) |
| `homography_dlt_vs_cv2` | PASS | 559.9 | 8 DLT directions on 4 point sets: max corner error 4.55e-13 px, max diff vs cv2 5.09e-05 px | corner reprojection <= 1e-3 px; dense diff vs cv2.getPerspectiveTransform <= 1e-2 px |
| `ransac_vs_cv2` | PASS | 75.0 | 3 outlier trials: worst inlier diff 6, mask agreement 0.950, clean error median 0.123 px max 0.485 px | inlier count diff <= 12; inlier mask agreement >= 0.85; error vs clean projection median <= 0.5 px, max <= 2.0 px |
| `warp_vs_cv2` | PASS | 1018.7 | 4 warp cases: max diff 0, worst mean 0.00000, pixels>1 0; 240x240 scratch 659 ms vs cv2 0.2 ms | uint8 output vs cv2.warpPerspective(INTER_LINEAR): max \|diff\| <= 1, pixels with \|diff\| > 1 must be 0, mean \|diff\| <= 0.05 |
| `morphology_vs_cv2` | PASS | 11.0 | 24 morphology checks vs OpenCV: 0 differing pixels (worst 0) | exact match with cv2.erode/dilate/morphologyEx for every mask, kernel and operation |
| `components_vs_cv2` | PASS | 200.1 | 8 CCL checks: 0 failed; stats max diff 0, centroid max diff 0.00e+00 | same component count and pixel partition (up to label numbering) as cv2.connectedComponentsWithStats for 4/8 connectivity; stats exact (empty background area only, since cv2 uses a sentinel row there); centroids <= 1e-6 |
| `ncc_vs_cv2` | PASS | 139.1 | 2 maps: max diff 2.02e-04, peak matches=True; scalar max diff 1.84e-09; zero-variance ok=True | NCC map vs cv2.matchTemplate(TM_CCOEFF_NORMED): synthetic max \|diff\| <= 1e-4, real project warp max \|diff\| <= 1e-3 (cv2 accumulates in float32) and mean <= 1e-4, same peak, peak matches direct float64 ncc <= 1e-5; scalar ncc <= 1e-5; zero-variance inputs return finite 0 |
| `t6_reader_vs_main` | PASS | 1863.4 | grid 8x8: T6 64/64 (100.0%) vs main 64/64 (100.0%), top-1 agreement 100.0%, time T6 1536 ms vs main 128 ms | T6 reader top-1 accuracy >= main reader accuracy - 5 percentage points and >= 85% on the same saved warp (speed is only reported) |

## Details

### `numpy_only_and_theory` - WARN

- Metrics: `module_files_checked`=5, `non_numpy_imports`=0, `theory_exists`=1, `theory_words`=243, `theory_questions`=4, `warp_pixel_loop_nodes`=2
- Tolerance: 5 module files must import/call NumPy only; THEORY.md present (>=100 words, >=4 questions); T6.2 warp pixel loops should be 0 (reported as WARN)
- homography.py: imports=['numpy']
- warp.py: imports=['numpy']
- morphology.py: imports=['numpy']
- components.py: imports=['numpy']
- template_match.py: imports=['numpy']

### `homography_dlt_vs_cv2` - PASS

- Metrics: `point_sets`=4, `directions_compared`=8, `max_corner_reproj_px`=0, `max_dense_diff_vs_cv2_px`=5.086e-05, `snapshots_skipped`=0
- Tolerance: corner reprojection <= 1e-3 px; dense diff vs cv2.getPerspectiveTransform <= 1e-2 px
- snap_1798052388680.png (8x8) fwd: corner_err=1.71e-13px dense_diff=3.05e-05px
- snap_1798052388680.png (8x8) rev: corner_err=1.71e-13px dense_diff=1.55e-05px
- snap_1798050037411.png (10x10) fwd: corner_err=2.84e-13px dense_diff=4.4e-05px
- snap_1798050037411.png (10x10) rev: corner_err=1.71e-13px dense_diff=2.71e-05px
- snap_1798052645810.png (16x16) fwd: corner_err=4.55e-13px dense_diff=5.09e-05px
- snap_1798052645810.png (16x16) rev: corner_err=7.11e-14px dense_diff=2.78e-05px
- synthetic_quad fwd: corner_err=2.27e-13px dense_diff=1.5e-05px
- synthetic_quad rev: corner_err=2.06e-13px dense_diff=3.04e-05px

### `ransac_vs_cv2` - PASS

- Metrics: `trials`=3, `worst_inlier_count_diff`=6, `worst_inlier_mask_agreement`=0.95, `worst_median_true_error_px`=0.1229, `worst_max_true_error_px`=0.4846, `scratch_total_ms`=38.81, `cv2_total_ms`=6.22
- Tolerance: inlier count diff <= 12; inlier mask agreement >= 0.85; error vs clean projection median <= 0.5 px, max <= 2.0 px
- outliers=20%: inliers scratch=90 cv2=96 count_diff=6 mask_agree=0.950 clean_err_med=0.122px max=0.417px time scratch=8.8ms cv2=1.8ms
- outliers=30%: inliers scratch=84 cv2=84 count_diff=0 mask_agree=1.000 clean_err_med=0.095px max=0.284px time scratch=11.1ms cv2=1.5ms
- outliers=40%: inliers scratch=72 cv2=72 count_diff=0 mask_agree=1.000 clean_err_med=0.123px max=0.485px time scratch=18.9ms cv2=2.9ms

### `warp_vs_cv2` - PASS

- Metrics: `cases`=4, `worst_max_abs_diff`=0, `worst_mean_abs_diff`=0, `pixels_with_diff_gt1`=0, `bench_240x240_scratch_ms`=659.4, `bench_240x240_cv2_ms`=0.19
- Tolerance: uint8 output vs cv2.warpPerspective(INTER_LINEAR): max |diff| <= 1, pixels with |diff| > 1 must be 0, mean |diff| <= 0.05
- gray_border0: shape=(55, 70) max_diff=0 mean_diff=0.00000 pixels_gt1=0
- gray_border17: shape=(55, 70) max_diff=0 mean_diff=0.00000 pixels_gt1=0
- color_border17: shape=(55, 70, 3) max_diff=0 mean_diff=0.00000 pixels_gt1=0
- project_t2_warp_snap_1798052388680.png_crop128: shape=(100, 112) max_diff=0 mean_diff=0.00000 pixels_gt1=0

### `morphology_vs_cv2` - PASS

- Metrics: `checks`=24, `differing_pixels_total`=0, `worst_check_differing_pixels`=0
- Tolerance: exact match with cv2.erode/dilate/morphologyEx for every mask, kernel and operation
- 24 checks (2 masks x 3 kernels x 4 operations), 0 differing pixels total

### `components_vs_cv2` - PASS

- Metrics: `checks`=8, `failed_checks`=0, `stats_max_abs_diff`=0, `centroid_max_abs_diff`=0, `scratch_ms_random100x80_conn8`=32.41, `cv2_ms_random100x80_conn8`=0.358
- Tolerance: same component count and pixel partition (up to label numbering) as cv2.connectedComponentsWithStats for 4/8 connectivity; stats exact (empty background area only, since cv2 uses a sentinel row there); centroids <= 1e-6
- project_ink_128 conn4: OK labels=5 (background + 5 blobs)
- project_ink_128 conn8: OK labels=5 (background + 5 blobs)
- random_100x80 conn4: OK labels=886 (background + 886 blobs)
- random_100x80 conn8: OK labels=170 (background + 170 blobs)
- zeros_40x40 conn4: OK labels=0 (background + 0 blobs)
- zeros_40x40 conn8: OK labels=0 (background + 0 blobs)
- ones_40x40 conn4: OK labels=1 (background + 1 blobs)
- ones_40x40 conn8: OK labels=1 (background + 1 blobs)

### `ncc_vs_cv2` - PASS

- Metrics: `map_cases`=2, `map_max_abs_diff`=0.000202492, `map_mean_abs_diff`=1.1296e-05, `peak_location_matches_cv2`=1, `scalar_max_abs_diff`=2e-09, `zero_variance_returns_zero`=1
- Tolerance: NCC map vs cv2.matchTemplate(TM_CCOEFF_NORMED): synthetic max |diff| <= 1e-4, real project warp max |diff| <= 1e-3 (cv2 accumulates in float32) and mean <= 1e-4, same peak, peak matches direct float64 ncc <= 1e-5; scalar ncc <= 1e-5; zero-variance inputs return finite 0
- synthetic_60x50_tpl16: map shape=(45, 35) max_diff=6.983e-07 (tol 0.0001) mean_diff=1.357e-07 peak=(8,10) same_argmax=True peak_vs_exact_ncc_diff=0.00e+00 -> PASS
- project_t2_warp_snap_1798052388680.png_cell0: map shape=(97, 97) max_diff=2.025e-04 (tol 0.001) mean_diff=1.130e-05 peak=(6,6) same_argmax=True peak_vs_exact_ncc_diff=0.00e+00 -> PASS
- scalar ncc vs cv2 on 3 equal-size pairs: max diff 1.836e-09
- zero-variance handling (scalar + both map inputs) -> 0 and finite: True

### `t6_reader_vs_main` - PASS

- Metrics: `grid`=8x8, `cells`=64, `main_accuracy_percent`=100, `t6_accuracy_percent`=100, `accuracy_drop_pp`=0, `top1_agreement_percent`=100, `main_read_ms`=128.3, `t6_read_ms`=1536.2, `t6_time_vs_main`=11.97
- Tolerance: T6 reader top-1 accuracy >= main reader accuracy - 5 percentage points and >= 85% on the same saved warp (speed is only reported)
- warp: results\T2\t2_warp_snap_1798052388680.png
- truth: experiments\Truth\truth_8.txt
