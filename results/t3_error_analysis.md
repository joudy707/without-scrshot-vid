# T3 error analysis

- Cells read: 1168
- Correct: 1149 (98.37%)
- Misread: 6
- Unreadable (no candidates): 13
- Wrong or unreadable: 19 / 1168 (1.63%)

## Confused pairs (misreads only)

- `O` -> `Q`: 2x — closed round shape; Q tail weak/missing after binarization
- `D` -> `O`: 1x — closed loop; D straight left stroke is lost at low resolution
- `L` -> `I`: 1x — thin vertical stroke; L foot is weak after binarization
- `T` -> `I`: 1x — top bar of T is faint/thin; the vertical stem dominates
- `L` -> `Y`: 1x — L foot + junction resembles the lower part of Y

## Unreadable cells

Cells with no letter candidates (blank/cut-off/noise cells). Per image: 1798052645810: 13.

## All wrong / unreadable cells

| image | row | col | true | read | confidence | top-3 candidates | cause |
|---|---:|---:|---|---|---:|---|---|
| 1798052556981 | 14 | 11 | D | O | 0.92 | O:0.920 / D:0.905 / Q:0.841 | closed loop; D straight left stroke is lost at low resolution |
| 1798052645810 | 0 | 3 | I | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 0 | 13 | L | I | 0.74 | I:0.740 / T:0.703 / Y:0.696 | thin vertical stroke; L foot is weak after binarization |
| 1798052645810 | 1 | 2 | T | I | 0.852 | I:0.852 / T:0.807 / Y:0.789 | top bar of T is faint/thin; the vertical stem dominates |
| 1798052645810 | 1 | 7 | L | Y | 0.7 | Y:0.700 / L:0.688 / I:0.643 | L foot + junction resembles the lower part of Y |
| 1798052645810 | 2 | 3 | O | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 3 | 0 | L | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 3 | 1 | Y | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 3 | 2 | I | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 3 | 7 | I | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 4 | 2 | L | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 4 | 5 | O | Q | 0.837 | Q:0.837 / O:0.796 / D:0.698 | closed round shape; Q tail weak/missing after binarization |
| 1798052645810 | 4 | 6 | I | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 6 | 0 | I | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 6 | 1 | L | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 8 | 0 | I | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 9 | 5 | I | - |  |  | no letter candidates (unreadable cell) |
| 1798052645810 | 10 | 8 | O | Q | 0.886 | Q:0.886 / O:0.865 / D:0.790 | closed round shape; Q tail weak/missing after binarization |
| 1798052645810 | 11 | 6 | I | - |  |  | no letter candidates (unreadable cell) |

## Notes

- `O->Q`: the reader sees the round loop and picks Q; the Q tail is the only difference and it is weak in blurred/low-contrast cells.
- `D->O`: D and O share the closed loop; the straight left stroke of D is thin after binarization, so the loop dominates the NCC score.
- `L->I`: the foot of L is short; at small cell sizes it disappears and only the vertical stroke remains (same shape as I).
- `L->Y`: the L foot plus the stem junction looks like the lower half of Y.
- `T->I`: the top bar of T is faint; the vertical stem matches I.
- Possible fixes: the holes feature (`use_holes=True`) is measured in `t3_holes_compare.csv`; a stronger aspect-ratio/ink-profile feature could separate L/I/T and O/Q.
