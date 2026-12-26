"""P09.1 on-demand diagnostic capture utility (never saves continuously).

Saves a timestamped folder under `results/bonus/diag_<timestamp>/` containing:
- raw_frame.png
- rectified_grid.png
- voted_matrix.json (matrix, top-3 candidates, confidence, dot features, found words, timings)
- cells/r{r}_c{c}_raw.png
- cells/r{r}_c{c}_seg.png (body in blue, dots in red, recovered faint dots highlighted)
"""
import json
import os
import time
import cv2
import numpy as np

from ar_wordsearch.pipeline import CELL
from ar_wordsearch.reader import remove_background


def save_diagnostic_bundle(
    out_root,
    mode,
    frame,
    warped,
    k,
    reader,
    words,
    found,
    voted_matrix=None,
    voted_cands=None,
    stage_ms=None,
    cell_px=CELL,
):
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
    out_dir = os.path.join(out_root, f"diag_{mode}_{stamp}")
    cells_dir = os.path.join(out_dir, "cells")
    os.makedirs(cells_dir, exist_ok=True)

    cv2.imwrite(os.path.join(out_dir, "raw_frame.png"), frame)
    if warped is None:
        with open(os.path.join(out_dir, "voted_matrix.json"), "w", encoding="utf-8") as f:
            json.dump({"mode": mode, "grid_found": False, "words": words}, f, indent=2, ensure_ascii=False)
        return out_dir

    rot = np.ascontiguousarray(np.rot90(warped, k or 0))
    cv2.imwrite(os.path.join(out_dir, "rectified_grid.png"), rot)
    cleaned = remove_background(rot)
    rows = cleaned.shape[0] // cell_px
    cols = cleaned.shape[1] // cell_px

    is_arabic = hasattr(reader, "read_cell_detailed")
    cell_records = []
    for r in range(rows):
        row_recs = []
        for c in range(cols):
            cell = cleaned[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px]
            cv2.imwrite(os.path.join(cells_dir, f"r{r}_c{c}_raw.png"), cell)

            if is_arabic:
                det = reader.read_cell_detailed(cell)
                seg = det.get("segmentation")
                if seg is not None:
                    vis = np.full((*seg.body_mask.shape, 3), 245, np.uint8)
                    vis[seg.body_mask > 0] = (200, 90, 20)   # body in blue (BGR)
                    vis[seg.dot_mask > 0] = (30, 30, 220)    # dots in red (BGR)
                    cv2.imwrite(os.path.join(cells_dir, f"r{r}_c{c}_seg.png"), vis)
                top3 = [[ch, round(float(sc), 4)] for ch, sc in det["top3"]]
                rec = {
                    "r": r, "c": c,
                    "pred": top3[0][0] if top3 else "",
                    "top3": top3,
                    "body_family": det.get("body_family"),
                    "body_family_score": round(float(det.get("body_family_score", 0.0)), 4),
                    "dot_count": det.get("dot_count", 0),
                    "raw_dot_components": det.get("raw_dot_components", 0),
                    "dot_pos": det.get("dot_pos", "none"),
                    "merged_dots": bool(det.get("merged_dots", False)),
                    "recovered_faint_dots": int(det.get("recovered_faint_dots", 0)),
                    "body_aspect": round(float(det.get("body_aspect", 0.0)), 3),
                    "body_holes": int(det.get("body_holes", 0)),
                }
            else:
                t3 = reader.read_cell(cell)
                top3 = [[ch, round(float(sc), 4)] for ch, sc in t3]
                rec = {
                    "r": r, "c": c,
                    "pred": top3[0][0] if top3 else "",
                    "top3": top3,
                }
            if voted_cands is not None and r < len(voted_cands) and c < len(voted_cands[r]):
                rec["voted_top3"] = [[ch, round(float(sc), 4)] for ch, sc in voted_cands[r][c]]
            row_recs.append(rec)
        cell_records.append(row_recs)

    found_summary = {}
    for w in words:
        m = found.get(w) if found else None
        if m:
            found_summary[w] = {
                "found": True,
                "doubt": bool(m.get("doubt", False)),
                "cells": m.get("cells", []),
                "occurrences": len(m.get("all", [m])),
            }
        else:
            found_summary[w] = {"found": False}

    payload = {
        "mode": mode,
        "grid_found": True,
        "rows": rows,
        "cols": cols,
        "rotation_k": int(k or 0),
        "stage_ms": dict(stage_ms or {}),
        "words": words,
        "found": found_summary,
        "voted_matrix": ["".join(row) for row in voted_matrix] if voted_matrix else None,
        "cells": cell_records,
    }
    with open(os.path.join(out_dir, "voted_matrix.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_dir
