"""Compare three tracker policies on identical synthetic sequences; writes new results.

Run: python tests/tracker_compare.py
Ground truth is used only here. Legacy classes reproduce the pre-change acceptance/fit rules.
"""
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.tracker import Tracker
from ar_wordsearch.reader import LetterReader
from experiments.t4_limits import tilt_homography, corner_errors


class Original(Tracker):
    def _supported_pose(self, *args):
        return True

    def _valid_quad(self, shape, quad):
        return cv2.isContourConvex(quad.astype(np.float32))

    def _fit(self, p0, p1):
        if len(p0) < self.min_points:
            return None
        H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
        if H is None or inl is None or inl.sum() < self.min_points:
            return None
        self.inliers = inl.ravel() == 1
        diff = cv2.perspectiveTransform(p0[self.inliers], H) - p1[self.inliers]
        self.error = float(np.linalg.norm(diff.reshape(-1, 2), axis=1).mean())
        return H if self.error <= 2 else None


class Margin(Original):
    def _valid_quad(self, shape, quad):
        if not Tracker._valid_quad(self, shape, quad):
            return False
        ratio = cv2.contourArea(quad) / cv2.contourArea(self.ref_quad)
        h, w = shape[:2]
        return (0.02 <= ratio <= 20 and quad[:, 0].min() >= -.15*w
                and quad[:, 0].max() <= 1.15*w and quad[:, 1].min() >= -.15*h
                and quad[:, 1].max() <= 1.15*h)


POLICIES = {"original": Original, "margin15": Margin, "supported": Tracker}
PAPERS = {8: "1798052388680", 10: "1798050037411", 16: "1798052645810"}


def affine(center, scale=1, angle=0, dx=0, dy=0):
    M = cv2.getRotationMatrix2D(tuple(map(float, center)), angle, scale)
    M[:, 2] += [dx, dy]
    return np.vstack([M, [0, 0, 1]])


def run_sequence(name, im, quad, transforms, policy, size):
    cls = POLICIES[policy]
    tr = cls()
    assert tr.start(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), quad)
    h, w = im.shape[:2]
    rows = []
    # Oracle tracker follows the same history but disables geometry rejection; diagnoses
    # a rejected pose without conflating a later loss of optical flow with the decision.
    oracle = Original()
    assert oracle.start(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), quad)
    for step, H in transforms:
        frame = cv2.warpPerspective(im, H, (w, h), flags=cv2.INTER_CUBIC,
                                    borderValue=(120, 120, 120))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gt = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), H).reshape(4, 2)
        oq = oracle.update(gray)
        q = tr.update(gray)
        error = corner_errors(q, gt)[0] if q is not None else None
        oe = corner_errors(oq, gt)[0] if oq is not None else None
        inside = bool((gt[:, 0] >= 0).all() and (gt[:, 0] < w).all()
                      and (gt[:, 1] >= 0).all() and (gt[:, 1] < h).all())
        rows.append(dict(size=size, sequence=name, policy=policy, step=step,
                         inside=inside, returned=q is not None, rmse_px=error,
                         acceptable=q is not None and error <= 5,
                         oracle_rmse_px=oe,
                         rejects_accurate_pose=q is None and oe is not None and oe <= 5,
                         reason=tr.reject_reason, **tr.quality))
        if q is None:
            break
    return rows


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(ROOT, "results", "T4", "tracker_compare_" + stamp)
    rows = []
    for size, snap in PAPERS.items():
        im = cv2.imread(os.path.join(ROOT, "data", "photos", "snap_" + snap + ".png"))
        b = detect_grid(im)
        assert b.found and b.rows == size and b.cols == size
        h, w = im.shape[:2]
        center = b.quad.mean(axis=0)
        transforms = [(a, tilt_homography(w, *center, a)) for a in range(1, 71)]
        for policy in POLICIES:
            rows.extend(run_sequence("old_tilt", im, b.quad, transforms, policy, size))
        # Place the entire grid well inside the image before ordinary movement trials.
        H0 = affine(center, .65, dx=w/2-center[0], dy=h/2-center[1])
        im = cv2.warpPerspective(im, H0, (w, h), borderValue=(120, 120, 120))
        quad = cv2.perspectiveTransform(b.quad.reshape(-1, 1, 2), H0).reshape(4, 2)
        center = quad.mean(axis=0)
        sequences = {
            "rotate_inside": [(a, affine(center, angle=a)) for a in range(1, 181, 2)],
            "zoom_in": [(i, affine(center, scale=1+i*.01)) for i in range(1, 31)],
            "zoom_out": [(i, affine(center, scale=1-i*.01)) for i in range(1, 31)],
            "partial_exit": [(i, affine(center, dx=i*3)) for i in range(1, 151)],
        }
        # Actual plane rotation about its centre with finite camera distance; unlike K R K^-1
        # this preserves the centre without a large virtual camera pan or unbounded expansion.
        src = quad.astype(np.float64)
        xy = src - center
        physical = []
        for a in range(1, 66):
            r = np.radians(a)
            depth = 1 - xy[:, 0] * np.sin(r) / w
            dst = center + np.c_[xy[:, 0]*np.cos(r), xy[:, 1]] / depth[:, None]
            physical.append((a, cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))))
        sequences["plane_tilt_inside"] = physical
        for name, transforms in sequences.items():
            for policy in POLICIES:
                rows.extend(run_sequence(name, im, quad, transforms, policy, size))
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with open(out + ".csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for size in PAPERS:
        for name in sorted({r['sequence'] for r in rows}):
            for policy in POLICIES:
                group = [r for r in rows if r['size'] == size and r['sequence'] == name and r['policy'] == policy]
                accepted = [r for r in group if r['acceptable']]
                summary.append(dict(size=size, sequence=name, policy=policy,
                    last_step=group[-1]['step'], returned=group[-1]['returned'],
                    largest_acceptable_step=max((r['step'] for r in accepted), default=None),
                    max_returned_rmse=max((r['rmse_px'] for r in group if r['returned']), default=None),
                    accurate_pose_rejections=sum(r['rejects_accurate_pose'] for r in group),
                    inside_rejections=sum(not r['returned'] and r['inside'] for r in group),
                    reason=group[-1]['reason']))
    # Count every detection call through the production pipeline for each policy.
    from ar_wordsearch import pipeline as pl
    real_tracker, real_detect = pl.Tracker, pl.detect_grid
    fixed = cv2.imread(os.path.join(ROOT, "data", "photos", "snap_1798050037411.png"))
    words = [s.strip() for s in open(os.path.join(ROOT, "data", "words", "words_10.txt")) if s.strip()]
    static = {}
    for policy, cls in POLICIES.items():
        count = [0]
        def detect(*a, **kw):
            count[0] += 1
            return real_detect(*a, **kw)
        pl.Tracker, pl.detect_grid = cls, detect
        pipe = pl.Pipeline(LetterReader(), words)
        states = Counter()
        for _ in range(150):
            pipe.process(fixed.copy())
            states[pipe.state] += 1
        static[policy] = dict(frames=150, detection_calls=count[0],
                              detection_percent=100*count[0]/150, states=dict(states))
    pl.Tracker, pl.detect_grid = real_tracker, real_detect
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(summary=summary, static=static), f, indent=2)
    print(out)
    for s in summary:
        if s['sequence'] == 'old_tilt' or s['policy'] == 'supported':
            print(s)
    print('static', static)


if __name__ == '__main__':
    main()
