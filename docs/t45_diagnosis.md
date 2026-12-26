# T4.5 diagnostic (synthetic only)

Reproduce: `python tests/tracker_conditions.py`.
Exact whole-cell 25% occlusion run: `results/archive/t45_conditions_20261225_164152.json` and CSV.
Preliminary area-based run (10x10 masks can cut cells): `results/archive/t45_conditions_20261225_164044.json`.
Isolated final rendering mask test: `results/archive/t45_mask_diagnostic_20261225_164253.json`.

Three photographed grids: 8x8, 10x10, 16x16. Each sequence has 80 frames with slow
translation, ten initially clear frames, progressive disturbance, a hold, then removal.
Occlusion covers 16/64, 25/100 and 64/256 complete cells, as a left-edge region or a
central block. Occluder is a flat opaque color during hold, not a real hand or pen.
Shadow tests use a moving Gaussian or hard-edged attenuation strip, multiplier >=0.35;
global dimming uses the same range. They are not camera/video tests.

## Tracking results

Both occlusion placements: all grids remain TRACK for all 80 frames, no full detection
after clean initialization. Max current tracker error <0.195 px. This demonstrates simple
synthetic occlusion tolerance, not tolerance to every moving hand/pen texture or light condition.

Moving soft shadow: current tracker first loss at frame 18/21/12 (8/10/16).
Moving hard shadow: current tracker first loss at frame 26/22/25.
For hard shadow, original tracker completes all 80 frames for all grids with max corner
RMSE 0.808/1.194/0.151 px. Thus the new uncertainty rejection regresses these lighting cases.
Original tracker also fails or drifts under other lighting cases; simply reverting it is
not a complete solution. Full-pipeline runs also lose TRACK and cycle through reacquisition.
Pipeline READ is time-sliced, so total recovery frame counts can vary with scheduling.

## Confirmed mechanisms

1. Pipeline passes raw grayscale to Tracker. Background normalization is used by grid
   detection fallback and letter reading, not the LK reference/current images.
2. The new corner uncertainty/point coverage rule can reject illumination-affected points
   while ground-truth corner error is still small. _accept calls _lose immediately on this
   rejection, bypassing the eight-frame optical-flow recovery grace used elsewhere.
3. free_cells discards covered connected regions that do not touch the grid boundary.
   A central 25% occlusion produces zero masked pixels in the final mask on all three grids,
   despite nonzero hidden_cells counters (computed before that boundary filter).
4. Edge occlusion final mask fraction is 25%/25%/20.02% for 8/10/16, respectively, in the
   isolated full-opacity test. The 16x16 mask under-detects the actual 25% covered cells.

Recommended next changes (not implemented): consistent photometric normalization for
reference and current LK images; evaluate uncertainty rejections under lighting before
immediate loss and use existing bounded recovery; validate interior occlusions instead of
unconditionally discarding them; report hidden count from the final rendering mask.
These need motion-plus-shadow/real video regression tests, not threshold loosening alone.

Only a diagnostic test and new results were added in this review. No production algorithms
were changed. T4.5 is partially implemented; dynamic lighting tolerance is not demonstrated.
