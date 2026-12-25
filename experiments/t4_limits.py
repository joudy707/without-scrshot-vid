"""T4.4 controlled scale, in-plane rotation, perspective tilt and tracking experiment.

Run from the project root, for example:
    python experiments/t4_limits.py snapshots/snap_....png experiments/Truth/truth.txt

Outputs are new CSV files under results/T4; existing results are left untouched.
The 95% reading and 5 px corner RMSE cutoffs are experiment criteria, not project specs.
"""
import argparse
import csv
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.tracker import Tracker

READ_ACCEPT_PCT = 95.0       # experiment criterion, not a formal project requirement
TRACK_RMSE_ACCEPT_PX = 5.0   # experiment criterion, not a formal project requirement
CELL_PX = 48


def load_truth(path):
    rows = [line.strip().upper() for line in open(path, encoding="utf-8") if line.strip()]
    if not rows or len({len(row) for row in rows}) != 1:
        raise SystemExit("Truth must be a non-empty rectangular letter grid")
    return rows


def read_accuracy(reader, grid, truth):
    if not grid.found or (grid.rows, grid.cols) != (len(truth), len(truth[0])):
        return None
    cands = reader.read_grid(grid.warped, CELL_PX)
    total = len(truth) * len(truth[0])
    correct = sum(bool(cands[r][c]) and cands[r][c][0][0] == truth[r][c]
                  for r in range(len(truth)) for c in range(len(truth[0])))
    return 100.0 * correct / total


def row_for(test, value, frame, reader, truth, track=None, angle=None, scale=None):
    grid = detect_grid(frame)
    shape_ok = bool(grid.found and (grid.rows, grid.cols) == (len(truth), len(truth[0])))
    acc = read_accuracy(reader, grid, truth) if shape_ok else None
    tr = track or {}
    return {
        "test": test, "value": value, "scale": scale, "angle_deg": angle,
        "detection_ok": bool(grid.found), "failure_reason": grid.reason or "",
        "detected_rows": grid.rows if grid.found else 0,
        "detected_cols": grid.cols if grid.found else 0,
        "shape_matches_truth": shape_ok,
        "cell_px": round(float(grid.cell_img_px), 2) if grid.found else "",
        "read_accuracy_pct": round(acc, 2) if acc is not None else "",
        "read_acceptable_95pct": bool(acc is not None and acc >= READ_ACCEPT_PCT),
        "track_returned": tr.get("returned", ""),
        "track_corner_rmse_px": tr.get("rmse", ""),
        "track_corner_max_error_px": tr.get("max_error", ""),
        "track_acceptable_5px": tr.get("acceptable", ""),
    }


def scale_values():
    # Coarse range followed by <=1 percentage-point scale steps near the old failure band.
    return [1.0, .8, .65, .5, .4] + [round(x, 2) for x in np.arange(.39, .219, -.01)]


def tilt_values():
    # Dense sampling around the previously reported 15-30 degree detection transition.
    return [0, 5, 10, 15] + list(range(16, 31)) + [35, 40, 50, 60, 70]


def rotation_frame(img, degrees):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(round(h * s + w * c)), int(round(h * c + w * s))
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(120, 120, 120))


def tilt_homography(width, cx, cy, angle):
    # Pinhole camera model: rotate the planar page about its vertical axis, fixing its centre.
    f = float(width)
    K = np.diag([f, f, 1.0])
    T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
    a = math.radians(angle)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0],
                  [-math.sin(a), 0, math.cos(a)]])
    H = T @ K @ R @ np.linalg.inv(K) @ np.linalg.inv(T)
    p = H @ np.array([cx, cy, 1.0])
    shift = np.array([[1, 0, cx - p[0] / p[2]],
                      [0, 1, cy - p[1] / p[2]], [0, 0, 1.0]])
    return shift @ H


def corner_errors(estimate, truth):
    # Match the same four physical corners despite cyclic/reversed corner ordering.
    options = [np.roll(truth, k, axis=0) for k in range(4)]
    rev = truth[::-1]
    options += [np.roll(rev, k, axis=0) for k in range(4)]
    deltas = [estimate - q for q in options]
    best = min(deltas, key=lambda d: float(np.sqrt(np.mean(np.sum(d * d, axis=1)))))
    return float(np.sqrt(np.mean(np.sum(best * best, axis=1)))), float(np.max(np.linalg.norm(best, axis=1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("truth")
    ap.add_argument("--out", default=None, help="optional output CSV path")
    args = ap.parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit("Cannot read input image: " + args.image)
    truth = load_truth(args.truth)
    reader = LetterReader()
    rows = []

    # Distance proxy: resize the complete image as if camera distance changed.
    for scale in scale_values():
        scaled = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rows.append(row_for("scale", scale, scaled, reader, truth, scale=scale))

    # In-plane rotation, with an expanded canvas to avoid clipping the sheet.
    for angle in range(0, 360, 15):
        rotated = rotation_frame(img, angle)
        rows.append(row_for("in_plane_rotation", angle, rotated, reader, truth, angle=angle))

    base = detect_grid(img)
    if not base.found or (base.rows, base.cols) != (len(truth), len(truth[0])):
        raise SystemExit("Baseline grid was not detected with the truth dimensions; cannot run tilt/tracking")
    h, w = img.shape[:2]
    cx, cy = base.quad.mean(axis=0)
    for angle in tilt_values():
        H = tilt_homography(w, cx, cy, angle)
        tilted = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(120, 120, 120))
        rows.append(row_for("perspective_tilt_detection_read", angle, tilted, reader, truth,
                            angle=angle))

    # Sequential one-degree motion tests tracking independently from fresh detection.
    tracker = Tracker()
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if not tracker.start(gray0, base.quad):
        raise SystemExit("Tracker could not initialize on baseline image")
    for angle in range(1, max(tilt_values()) + 1):
        H = tilt_homography(w, cx, cy, angle)
        frame = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(120, 120, 120))
        estimate = tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if estimate is None:
            track = {"returned": False, "rmse": "", "max_error": "", "acceptable": False}
        else:
            known = cv2.perspectiveTransform(base.quad.reshape(-1, 1, 2).astype(np.float32), H).reshape(4, 2)
            rmse, maxerr = corner_errors(estimate, known)
            track = {"returned": True, "rmse": round(rmse, 3),
                     "max_error": round(maxerr, 3),
                     "acceptable": rmse <= TRACK_RMSE_ACCEPT_PX}
        # Record every step so the first rejected frame is explicit, not inferred from a gap.
        rows.append({"test": "sequential_tracking", "value": angle, "scale": "", "angle_deg": angle,
                     "detection_ok": "", "failure_reason": ("tracker rejected pose geometry" if estimate is None else ""), "detected_rows": "",
                     "detected_cols": "", "shape_matches_truth": "", "cell_px": "",
                     "read_accuracy_pct": "", "read_acceptable_95pct": "",
                     "track_returned": track["returned"], "track_corner_rmse_px": track["rmse"],
                     "track_corner_max_error_px": track["max_error"],
                     "track_acceptable_5px": track["acceptable"]})
        if estimate is None:
            break

    fields = ["test", "value", "scale", "angle_deg", "detection_ok", "failure_reason",
              "detected_rows", "detected_cols", "shape_matches_truth", "cell_px",
              "read_accuracy_pct", "read_acceptable_95pct", "track_returned",
              "track_corner_rmse_px", "track_corner_max_error_px", "track_acceptable_5px"]
    out = args.out or os.path.join(ROOT, "results", "T4",
                                   f"t4_limits_improved_{len(truth)}x{len(truth[0])}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"criteria: read >= {READ_ACCEPT_PCT:.0f}%; tracking corner RMSE <= {TRACK_RMSE_ACCEPT_PX:.1f}px")
    print("test,value,detection,shape,cell_px,read_pct,track_returned,track_rmse_px,track_acceptable")
    for r in rows:
        if r["test"] in ("scale", "perspective_tilt_detection_read", "sequential_tracking"):
            print(f"{r['test']},{r['value']},{r['detection_ok']},{r['shape_matches_truth']},"
                  f"{r['cell_px']},{r['read_accuracy_pct']},{r['track_returned']},"
                  f"{r['track_corner_rmse_px']},{r['track_acceptable_5px']}")
    print("saved", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
