# T3 orientation experiment

Each flattened grid is read at 0, 90, 180 and 270 degrees. The chosen rotation is the one with the most **exact words found** (tie-break: total words, then mean confidence), so the decision uses the search result, not confidence alone.

## Real grids (results/T2 warps)

- Images tested: 10
- Chosen rotation = 0 degrees: 10/10

| image | rotation | exact | with doubt | mean conf | chosen |
|---|---:|---:|---:|---:|---|
| t2_warp_snap_1798049985198.png | 0 | 8 | 0 | 0.962 | yes |
| t2_warp_snap_1798049985198.png | 90 | 0 | 0 | 0.529 |  |
| t2_warp_snap_1798049985198.png | 180 | 0 | 0 | 0.817 |  |
| t2_warp_snap_1798049985198.png | 270 | 0 | 0 | 0.531 |  |
| t2_warp_snap_1798050037411.png | 0 | 8 | 0 | 0.96 | yes |
| t2_warp_snap_1798050037411.png | 90 | 0 | 0 | 0.541 |  |
| t2_warp_snap_1798050037411.png | 180 | 0 | 0 | 0.825 |  |
| t2_warp_snap_1798050037411.png | 270 | 0 | 0 | 0.545 |  |
| t2_warp_snap_1798050068854.png | 0 | 8 | 0 | 0.965 | yes |
| t2_warp_snap_1798050068854.png | 90 | 0 | 0 | 0.518 |  |
| t2_warp_snap_1798050068854.png | 180 | 0 | 0 | 0.82 |  |
| t2_warp_snap_1798050068854.png | 270 | 0 | 0 | 0.527 |  |
| t2_warp_snap_1798052317974.png | 0 | 5 | 0 | 0.941 | yes |
| t2_warp_snap_1798052317974.png | 90 | 0 | 0 | 0.554 |  |
| t2_warp_snap_1798052317974.png | 180 | 0 | 0 | 0.799 |  |
| t2_warp_snap_1798052317974.png | 270 | 0 | 0 | 0.557 |  |
| t2_warp_snap_1798052388680.png | 0 | 5 | 0 | 0.945 | yes |
| t2_warp_snap_1798052388680.png | 90 | 0 | 0 | 0.531 |  |
| t2_warp_snap_1798052388680.png | 180 | 0 | 0 | 0.797 |  |
| t2_warp_snap_1798052388680.png | 270 | 0 | 0 | 0.538 |  |
| t2_warp_snap_1798052421109.png | 0 | 5 | 0 | 0.94 | yes |
| t2_warp_snap_1798052421109.png | 90 | 0 | 0 | 0.51 |  |
| t2_warp_snap_1798052421109.png | 180 | 0 | 0 | 0.798 |  |
| t2_warp_snap_1798052421109.png | 270 | 0 | 0 | 0.524 |  |
| t2_warp_snap_1798052556981.png | 0 | 12 | 0 | 0.933 | yes |
| t2_warp_snap_1798052556981.png | 90 | 0 | 0 | 0.574 |  |
| t2_warp_snap_1798052556981.png | 180 | 0 | 0 | 0.8 |  |
| t2_warp_snap_1798052556981.png | 270 | 0 | 0 | 0.565 |  |
| t2_warp_snap_1798052645810.png | 0 | 7 | 1 | 0.819 | yes |
| t2_warp_snap_1798052645810.png | 90 | 0 | 0 | 0.611 |  |
| t2_warp_snap_1798052645810.png | 180 | 0 | 0 | 0.74 |  |
| t2_warp_snap_1798052645810.png | 270 | 0 | 0 | 0.602 |  |
| t2_warp_snap_1798052751155.png | 0 | 5 | 0 | 0.948 | yes |
| t2_warp_snap_1798052751155.png | 90 | 0 | 0 | 0.529 |  |
| t2_warp_snap_1798052751155.png | 180 | 0 | 0 | 0.792 |  |
| t2_warp_snap_1798052751155.png | 270 | 0 | 0 | 0.541 |  |
| t2_warp_snap_1798052797032.png | 0 | 8 | 0 | 0.955 | yes |
| t2_warp_snap_1798052797032.png | 90 | 0 | 0 | 0.558 |  |
| t2_warp_snap_1798052797032.png | 180 | 0 | 0 | 0.824 |  |
| t2_warp_snap_1798052797032.png | 270 | 0 | 0 | 0.559 |  |

## Ambiguous letters test (N, S, Z, H, O, X only)

Grid: 10x10, only the six 180-degree-symmetric letters; words: NOSZH, ZOXNS, HONZX, SOHZN, NOXZH.

| rotation | exact | with doubt | mean conf | chosen |
|---:|---:|---:|---:|---|
| 0 | 5 | 0 | 0.968 | yes |
| 90 | 0 | 0 | 0.591 |  |
| 180 | 5 | 0 | 0.952 |  |
| 270 | 0 | 0 | 0.592 |  |

Observations:

- 0 and 180 degrees both read the ambiguous letters with similar confidence (0.968 vs 0.952), so confidence alone cannot tell the two orientations apart.
- Words are searched in all 8 directions, so a word placed at 0 degrees is still found at 180 degrees (start and end cells swapped, direction reversed). A grid made only of these symmetric letters is therefore identical as a puzzle when turned upside down; the tie is broken by confidence.
- 90 and 270 degrees are clearly wrong: the letters are rotated sideways, confidence drops and no words are found.
- Real grids contain non-symmetric letters (A, B, C, ...), so at 180 degrees those cells are misread and the number of words found drops; that is what selects 0 degrees in the table above.
