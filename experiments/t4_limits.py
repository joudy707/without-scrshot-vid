"""Smallest cell size and largest tilt:
python experiments/t4_limits.py snapshot.png truth.txt   (snapshot: paper upright, grid visible)
truth.txt = the correct letters, one row per line."""
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.tracker import Tracker

img = cv2.imread(sys.argv[1])
truth = [l.strip().upper() for l in open(sys.argv[2]) if l.strip()]
reader = LetterReader()


def accuracy(frame):
    """(cell size in pixels, % correct letters), or (None, None) if no grid was found."""
    g = detect_grid(frame)
    if not g.found or (g.rows, g.cols) != (len(truth), len(truth[0])):
        return None, None
    cands = reader.read_grid(g.warped, 48)
    ok = sum(bool(cands[r][c]) and cands[r][c][0][0] == truth[r][c] for r in range(g.rows) for c in range(g.cols))
    return round(g.cell_img_px, 1), round(100 * ok / (g.rows * g.cols), 1)


rows = []
for scale in (1.0, 0.8, 0.65, 0.5, 0.4, 0.33, 0.27, 0.22):         # moving the paper away
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cell, acc = accuracy(small)
    rows.append(("size", scale, cell, acc))
h, w = img.shape[:2]
cx, cy = detect_grid(img).quad.mean(0)                              # rotate around the grid centre
f = float(w)
K0 = np.diag([f, f, 1.0])
T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
for angle in (0, 15, 30, 40, 50, 55, 60, 65, 70):                   # tilting the paper
    a = np.radians(angle)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    H = T @ K0 @ R @ np.linalg.inv(K0) @ np.linalg.inv(T)
    p = H @ [cx, cy, 1]                                   # keep the grid centre in place
    H = np.array([[1, 0, cx - p[0] / p[2]], [0, 1, cy - p[1] / p[2]], [0, 0, 1.0]]) @ H
    tilted = cv2.warpPerspective(img, H, (w, h), borderValue=(120, 120, 120))
    cell, acc = accuracy(tilted)
    rows.append(("tilt", angle, cell, acc))
# Tracking: lock the grid upright, then tilt it a little at a time (1 degree per frame)
g0 = detect_grid(img)
tracker = Tracker()
gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
if g0.found and tracker.start(gray0, g0.quad):
    n_r, n_c = g0.rows, g0.cols
    dst = np.float32([[0, 0], [n_c * 48, 0], [n_c * 48, n_r * 48], [0, n_r * 48]])
    for angle in range(1, 76):
        a = np.radians(angle)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        H = T @ K0 @ R @ np.linalg.inv(K0) @ np.linalg.inv(T)
        p = H @ [cx, cy, 1]                                   # keep the grid centre in place
        H = np.array([[1, 0, cx - p[0] / p[2]], [0, 1, cy - p[1] / p[2]], [0, 0, 1.0]]) @ H
        frame = cv2.warpPerspective(img, H, (w, h), borderValue=(120, 120, 120))
        quad = tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if quad is None:
            rows.append(("track_lost_at", angle, None, None))
            break
        if angle % 10 == 0:
            true = cv2.perspectiveTransform(g0.quad.reshape(-1, 1, 2).astype(np.float32), H).reshape(4, 2)
            warped = cv2.warpPerspective(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                         cv2.getPerspectiveTransform(np.float32(quad), dst),
                                         (n_c * 48, n_r * 48))
            c = reader.read_grid(warped, 48)
            ok = sum(bool(c[r][k]) and c[r][k][0][0] == truth[r][k] for r in range(n_r) for k in range(n_c))
            err = round(float(np.abs(quad - true).max()), 1)
            rows.append(("track_tilt", angle, err, round(100 * ok / (n_r * n_c), 1)))
for r in rows:
    print(f"{r[0]:5s} {r[1]:>5}  cell_px={r[2]}  letters_correct={r[3]}%")
os.makedirs("results", exist_ok=True)
with open("results/t4_limits.csv", "w", newline="") as f:
    csv.writer(f).writerows([("test", "value", "cell_px", "letters_correct_percent")] + rows)
