"""T4 - follow the grid corners with Lucas-Kanade + RANSAC homography."""
import copy
import cv2
import numpy as np
from .grid import flatten

LK = dict(winSize=(21, 21), maxLevel=3)
# Experimental quality budgets, not universal physical limits. Coverage guards the
# extrapolation geometry; the uncertainty budget matches the existing T4 pose metric.
MIN_VISIBLE_COVERAGE = 0.25
MAX_CORNER_UNCERTAINTY_PX = 5.0


class Tracker:
    def __init__(self, min_points=12, max_miss=8):
        self.max_miss, self.misses = max_miss, 0
        self.min_points = min_points
        self.prev = self.pts = self.quad = None
        self.ref = self.ref_pts = self.ref_quad = self.alive = self.H = None
        self.error = 0.0
        self.reject_reason = ""
        self.quality = {}
        self.attempts = []
        self.last_path = "raw"
        self._prev_normalized = self._ref_normalized = None
        self._normalized_roi = None

    def start(self, gray, quad):
        """Pick corner points inside the grid. quad = 4x2 image coordinates."""
        quad = np.float32(quad)
        big = quad.mean(0) + (quad - quad.mean(0)) * 1.35   # also use the title and word list around the grid
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, big.astype(np.int32), 255)
        pts = cv2.goodFeaturesToTrack(gray, 250, 0.01, 8, mask=mask)
        if pts is None or len(pts) < self.min_points:
            return False
        self.prev, self.pts, self.quad = gray, pts, quad
        # keep the first view as a reference, so errors do not add up frame after frame
        self.ref, self.ref_pts, self.ref_quad = gray.copy(), pts.copy(), quad.copy()
        self.alive, self.H, self.misses = np.arange(len(pts)), np.eye(3), 0
        self._prev_normalized = self._ref_normalized = None
        self._normalized_roi = None
        self.attempts, self.reject_reason = [], ""
        self.last_path, self.quality, self.error = "raw", {}, 0.0
        return True

    def update(self, gray):
        """Start raw, switch on failure, retain the successful image representation.

        The shallow trials replace arrays, not their shared contents. Their failed fits,
        inlier sets, recovery and geometry checks cannot change the accepted pose/history.
        Staying on the accepted representation avoids alternation between photometrically
        biased raw reference correction and corrected images while a shadow is moving.
        """
        if self.pts is None:
            return None
        attempts = []
        geometry_failed = False
        preferred = self.last_path
        for path in (preferred, "normalized" if preferred == "raw" else "raw"):
            trial = copy.copy(self)
            trial.quality, trial.reject_reason = {}, ""
            if path == "normalized":
                roi = self._normalization_roi(self.pts, gray.shape)
                previous = self._prev_normalized if roi == self._normalized_roi else None
                reference = self._ref_normalized
                if previous is None:
                    previous = self._normalize(self.prev, roi)
                if reference is None:
                    reference = self._normalize(self.ref, self._normalization_roi(self.ref_pts, self.ref.shape))
                current = self._normalize(gray, roi)
                trial.prev, trial.ref = previous, reference
            else:
                current = gray
            result = trial._update_raw(current)
            success = result is not None and trial.misses == 0
            attempts.append(dict(path=path, accepted=success, reason=trial.reject_reason,
                                 error=trial.error, quality=dict(trial.quality)))
            if success:
                # Preserve raw reference/previous images for the next raw attempt.
                raw_reference = self.ref
                self.__dict__.update(trial.__dict__)
                self.ref, self.prev = raw_reference, gray
                self._prev_normalized = current if path == "normalized" else None
                self._normalized_roi = roi if path == "normalized" else None
                self._ref_normalized = reference if path == "normalized" else self._ref_normalized
                self.attempts, self.last_path = attempts, path
                return result
            geometry_failed = geometry_failed or result is None
        self.attempts = attempts
        self.reject_reason = "; ".join(a['path'] + ": " + (a['reason'] or 'recovery failed')
                                       for a in attempts)
        self.quality = dict(attempts[-1]['quality'])
        # Retain the existing geometry-loss behavior and the existing short optical-flow
        # recovery grace. A failed trial never installs its H, points or previous frame.
        if geometry_failed:
            return self._lose()
        self.misses += 1
        return self.quad if self.misses <= self.max_miss else self._lose()

    @staticmethod
    def _normalization_roi(points, shape):
        """Include every LK pyramid patch; tile alignment avoids pointless cache churn."""
        h, w = shape[:2]
        p = np.asarray(points).reshape(-1, 2)
        radius = ((max(LK['winSize']) - 1) // 2) * 2 ** LK['maxLevel']
        lo = np.floor((p.min(axis=0) - radius) / 32).astype(int) * 32
        hi = np.ceil((p.max(axis=0) + radius + 1) / 32).astype(int) * 32
        return max(0, lo[0]), max(0, lo[1]), min(w, hi[0]), min(h, hi[1])

    @staticmethod
    def _normalize(gray, roi):
        """Reuse full-resolution correction within the region containing the LK patches.

        Cropping saves morphology cost on irrelevant camera background at 720p. Previous
        and current frames use exactly the same ROI; the reference uses its fixed support.
        """
        x0, y0, x1, y1 = roi
        out = gray.copy()
        out[y0:y1, x0:x1] = flatten(gray[y0:y1, x0:x1])
        return out

    def _update_raw(self, gray):
        """New corners, or None when tracking is lost."""
        if self.pts is None:
            return None
        if self.misses:                               # hidden: try to find it again
            return self._recover(gray)
        new, ok1, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **LK)
        if new is None or ok1 is None:
            self.reject_reason = "forward optical flow failed"
            return self._recover(gray)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, new, None, **LK)
        if back is None or ok2 is None:
            self.reject_reason = "backward optical flow failed"
            return self._recover(gray)
        # forward-backward check: a good point returns to where it started
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) \
            & (np.linalg.norm((back - self.pts).reshape(-1, 2), axis=1) < 1.0)
        ids, p1 = self.alive[good], new[good]
        H = self._fit(self.ref_pts[ids], p1)          # reference -> current
        if H is None:
            return self._recover(gray)
        # _correct may run another fit and replace self.inliers, even when it fails.
        candidate_inliers, candidate_error = self.inliers.copy(), self.error
        candidate = (H, ids[candidate_inliers], p1[candidate_inliers])
        fixed = self._correct(gray, H)
        if fixed is None:
            self.inliers, self.error = candidate_inliers, candidate_error
            fixed = candidate
        return self._accept(gray, *fixed)

    def _accept(self, gray, H, ids, pts):
        try:
            quad = cv2.perspectiveTransform(self.ref_quad.reshape(-1, 1, 2), H).reshape(4, 2)
        except cv2.error:
            self.reject_reason = "corner projection failed"
            return self._lose()
        if not self._valid_quad(gray.shape, quad):
            self.reject_reason = "invalid quadrilateral geometry"
            return self._lose()
        if not self._supported_pose(gray.shape, H, ids, pts, quad):
            return self._lose()
        self.prev, self.pts, self.quad, self.alive, self.H = gray, pts, quad, ids, H
        self.misses = 0
        return quad

    def _valid_quad(self, frame_shape, quad):
        """Reject projective solutions whose extrapolated paper geometry is implausible.

        The optical-flow inlier error is local to tracked points. Geometry and visible
        support are checked separately; no fixed frame margin is imposed on the corners.
        """
        q = np.asarray(quad, dtype=np.float64)
        ref = np.asarray(self.ref_quad, dtype=np.float64)
        if q.shape != (4, 2) or not np.isfinite(q).all():
            return False
        if not cv2.isContourConvex(q.astype(np.float32)):
            return False

        def signed_area(points):
            x, y = points[:, 0], points[:, 1]
            return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

        area, ref_area = signed_area(q), signed_area(ref)
        if area * ref_area <= 0 or abs(ref_area) < 1:
            return False
        return True

    def _supported_pose(self, shape, H, ids, pts, quad):
        """Check visible support and linearized sensitivity, without known corner locations.

        At least a quarter of the visible grid must be spanned by the support hull; twelve
        points concentrated in a small patch are not enough to extrapolate four corners.
        Corner sensitivity uses a one-pixel localization noise floor and a two-sigma 5 px
        budget (the T4 experimental pose accuracy budget). This is an uncertainty estimate,
        not a guarantee of absolute corner accuracy or a calibrated probability.
        """
        def reject(reason):
            self.reject_reason = reason
            return False

        self.quality = {}
        h, w = shape[:2]
        p = np.asarray(pts).reshape(-1, 2)
        visible = (np.isfinite(p).all(axis=1) & (p[:, 0] >= 0) & (p[:, 0] < w)
                   & (p[:, 1] >= 0) & (p[:, 1] < h))
        p = p[visible].astype(np.float64)
        if len(p) < self.min_points:
            return reject("too few visible inliers")
        source = self.ref_pts[np.asarray(ids)[visible]].reshape(-1, 2).astype(np.float64)
        frame_quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        area, _ = cv2.intersectConvexConvex(quad.astype(np.float32), frame_quad)
        hull = cv2.convexHull(p.astype(np.float32))
        covered, _ = cv2.intersectConvexConvex(hull, quad.astype(np.float32))
        coverage = float(covered / max(area, 1.0))
        self.quality.update(visible_inliers=len(p), visible_area=float(area), coverage=coverage)
        if area <= 0 or coverage < MIN_VISIBLE_COVERAGE:
            return reject("insufficient spatial support")

        # A projective pole crossing the paper makes finite-looking corners misleading.
        corners = np.c_[self.ref_quad.astype(np.float64), np.ones(4)]
        depth = corners @ H[2]
        if not np.isfinite(depth).all() or not (np.all(depth > 0) or np.all(depth < 0)):
            return reject("projective pole crosses paper")

        # Normalize coordinates to condition the eight-parameter homography Jacobian.
        center = self.ref_quad.mean(axis=0).astype(np.float64)
        scale = max(float(np.linalg.norm(np.ptp(self.ref_quad, axis=0))), 1.0)
        S = np.array([[scale, 0, center[0]], [0, scale, center[1]], [0, 0, 1.]])
        A = H @ S
        if abs(A[2, 2]) < 1e-12:
            return reject("singular projective normalization")
        A = A / A[2, 2]

        def jacobian(points):
            xy = (points - center) / scale
            v = np.c_[xy, np.ones(len(xy))]
            d = v @ A[2]
            uv = (v @ A[:2].T) / d[:, None]
            J = np.zeros((2 * len(xy), 8), np.float64)
            J[0::2, :3] = v / d[:, None]
            J[1::2, 3:6] = v / d[:, None]
            J[0::2, 6:] = -uv[:, :1] * xy / d[:, None]
            J[1::2, 6:] = -uv[:, 1:] * xy / d[:, None]
            return J, uv

        J, fitted = jacobian(source)
        _, sv, vt = np.linalg.svd(J, full_matrices=False)
        if sv[-1] <= sv[0] * 1e-10:
            return reject("degenerate point distribution")
        residual = float(np.sqrt(np.mean(np.sum((fitted - p) ** 2, axis=1))))
        sigma = max(1.0, residual / np.sqrt(2.0))
        C = (vt.T * (sigma / sv) ** 2) @ vt
        Q, _ = jacobian(self.ref_quad.astype(np.float64))
        variance = np.maximum(0, np.einsum("ij,jk,ik->i", Q, C, Q)).reshape(4, 2).sum(axis=1)
        uncertainty = float(2 * np.sqrt(variance.max()))
        self.quality.update(corner_uncertainty_px=uncertainty, residual_px=residual)
        if residual > 2.0 or not np.isfinite(uncertainty) or uncertainty > MAX_CORNER_UNCERTAINTY_PX:
            return reject("unreliable corner extrapolation")
        self.reject_reason = ""
        return True

    def _recover(self, gray):
        """Keep the last corners for a short time while looking for the paper again."""
        fixed = self._correct(gray, self.H)
        if fixed is not None:
            return self._accept(gray, *fixed)
        self.misses += 1
        return self.quad if self.misses <= self.max_miss else self._lose()

    def _fit(self, p0, p1):
        """RANSAC homography, or None if there are too few good points."""
        if len(p0) < self.min_points:
            self.reject_reason = "too few flow correspondences"
            return None
        H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
        if H is None or inl is None or inl.sum() < self.min_points or inl.sum() < 0.5 * len(p0):
            self.reject_reason = "insufficient RANSAC consensus"
            return None
        self.inliers = inl.ravel() == 1
        diff = cv2.perspectiveTransform(p0[self.inliers], H) - p1[self.inliers]
        self.error = float(np.linalg.norm(diff.reshape(-1, 2), axis=1).mean())
        if not np.isfinite(self.error) or self.error > 2.0:
            self.reject_reason = "reprojection error exceeds 2 px"
            return None
        return H

    def _correct(self, gray, H):
        """Undo the motion, compare with the reference and fix the small error left.
        Also brings back points that were hidden under a hand."""
        h, w = self.ref.shape
        flat = cv2.warpPerspective(gray, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.ref, flat, self.ref_pts, None, **LK)
        if q is None or ok is None:
            self.reject_reason = "reference optical flow failed"
            return None
        good = (ok.ravel() == 1) & (np.linalg.norm((q - self.ref_pts).reshape(-1, 2), axis=1) < 6)
        if good.sum() < self.min_points:
            self.reject_reason = "too few reference correspondences"
            return None
        cur = cv2.perspectiveTransform(q[good], H)
        H2 = self._fit(self.ref_pts[good], cur)
        if H2 is None:
            return None
        return H2, np.nonzero(good)[0][self.inliers], cur[self.inliers]

    def _lose(self):
        self.pts = None
        return None
