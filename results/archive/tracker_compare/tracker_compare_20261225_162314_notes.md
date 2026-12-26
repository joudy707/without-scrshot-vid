# T4 tracker reliability comparison

Run: `python tests/t44_tracker_compare.py`.
Raw per-frame measurements: `tracker_compare_20261225_162314.csv`.
Summary and fixed-scene detection counts: `tracker_compare_20261225_162314.json`.

Only tracker.py production logic changed. Policies in the test reproduce the original
convexity-only acceptance rule and the former 15% image-margin rule. Ground truth is
used only by the experiment. No physical video was available for this comparison.

## Criteria and rationale

- Evaluation uses the existing experimental 5 px corner RMSE budget. It is not a formal spec.
- Production preserves 12 minimum inliers, RANSAC 3 px and mean residual 2 px; adds majority
  consensus to avoid a minority of points defining the pose.
- Inlier hull must cover at least 25% of the visible grid: a deliberately conservative
  spatial support policy, not a physical limit. Dense local clusters cannot replace spread.
- Linearized eight-parameter homography covariance uses an assumed localization standard
  deviation of at least 1 px, and rejects a maximum corner radial two-sigma uncertainty
  above 5 px. The noise floor avoids trusting nearly zero residuals from the correction
  warp. The covariance is conditional on the fitted model and independent noise; it is
  neither a calibrated confidence interval nor a bound on actual ground-truth error.
- Horizon crossings, nonfinite corners, nonconvex or reversed quadrilaterals are rejected.
- Fixed image margins and reference area-ratio cutoffs are removed.

## Original synthetic tilt: largest tested acceptable angle (RMSE <= 5 px)

| Grid | Original | Margin 15% | Support policy | New first rejection |
|---|---:|---:|---:|---:|
| 8 | 55 | 30 | 37 | 38 |
| 10 | 64 | 30 | 44 | 45 |
| 16 | 57 | 36 | 38 | 39 |

Max returned corner errors: original 80828.633 / 75061.492 / 10178.392 px;
support policy 0.036 / 0.377 / 0.023 px (8/10/16 respectively).
The original policy's late returned coordinates are not evidence of valid tracking.
The new policy also rejects accurate poses: at its first rejection in all three tilt
sequences the original oracle still has RMSE <=5 px. This is a conservative false rejection
under the ground-truth evaluation, not proof of actual estimation failure.

## Natural synthetic movements

For all three grids: progressive in-frame rotation through 179 degrees, zoom 0.70 to 1.30,
and physical plane tilt through 65 degrees completed with no rejection. All true grid
corners remained in frame in these sequences. Maximum support-policy error across these
sequences was 0.065 px. The page was initially reduced and centered; these are synthetic
warps of existing photos, without real motion blur, camera focus or lighting changes.

Partial exit (3 px translation per frame), last accepted translation in pixels:

| Grid | Original | Margin 15% | Support policy |
|---|---:|---:|---:|
| 8 | 387 (some earlier returns exceeded 5 px) | 213 | 195 |
| 10 | 450 (sequence end) | 357 | 393 |
| 16 | 450 (sequence end) | 285 | 285 |

The support policy accepted right overhangs of 57 / 163 / 98 px, with visible grid area
78.3% / 67.0% / 66.6% (8/10/16). Thus partial exit is allowed, but uncertainty can stop
tracking while considerable visible area remains. Each partial-exit sequence also has
one rejection of an accurate oracle pose. In total: six such rejections for the new
policy, six for the margin policy, and zero for the original (which instead permits
very large returned errors). There are zero rejections with the grid fully in frame
in the tested natural-movement sequences.

Fixed scene: all policies ran 2 full detections in 150 frames = 1.333%, below 20%.
This uses repeated still images through the production Pipeline, not real video.

## Verification

`test_grid.py`, `test_reader.py`, `test_search.py`: pass.
`test_tracker.py`: eight tests pass, including minority RANSAC consensus, collinear and
clustered support, partial visibility, bad geometry, and policy sensitivity.
For well-spread partial support, uncertainty=1.515 px: budgets 2.5/5/10 all accept.
For sparse partial support, uncertainty=6.245 px: budgets 2.5/5 reject, 10 accepts.
For a dense local patch covering 20.25%: coverage policies 12.5/25/50% accept/reject/reject.
These tests illustrate policy tradeoffs; they do not establish universal optimal thresholds.

The new rule is safer than accepting arbitrary off-image extrapolation and extends the
old tilt range beyond the 15% margin cutoff, but it does not eliminate conservative
false rejections. Real partial-occlusion/video validation is still required.
