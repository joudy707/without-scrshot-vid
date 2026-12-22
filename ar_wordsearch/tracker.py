"""T4 - follow the grid corners with Lucas-Kanade + RANSAC homography."""
import cv2
import numpy as np

LK = dict(winSize=(21, 21), maxLevel=3)


class Tracker:
    def __init__(self, min_points=12, max_miss=8):
        self.max_miss, self.misses = max_miss, 0
        self.min_points = min_points
        self.prev = self.pts = self.quad = None
        self.ref = self.ref_pts = self.ref_quad = self.alive = self.H = None
        self.error = 0.0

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
        return True

    def update(self, gray):
        """New corners, or None when tracking is lost."""
        if self.pts is None:
            return None
        if self.misses:                               # hidden: try to find it again
            return self._recover(gray)
        new, ok1, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **LK)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, new, None, **LK)
        # forward-backward check: a good point returns to where it started
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) \
            & (np.linalg.norm((back - self.pts).reshape(-1, 2), axis=1) < 1.0)
        ids, p1 = self.alive[good], new[good]
        H = self._fit(self.ref_pts[ids], p1)          # reference -> current
        if H is None:
            return self._recover(gray)
        fixed = self._correct(gray, H) or (H, ids[self.inliers], p1[self.inliers])
        return self._accept(gray, *fixed)

    def _accept(self, gray, H, ids, pts):
        quad = cv2.perspectiveTransform(self.ref_quad.reshape(-1, 1, 2), H).reshape(4, 2)
        if not cv2.isContourConvex(quad):
            return self._lose()
        self.prev, self.pts, self.quad, self.alive, self.H = gray, pts, quad, ids, H
        self.misses = 0
        return quad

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
            return None
        H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
        if H is None or inl.sum() < self.min_points:
            return None
        self.inliers = inl.ravel() == 1
        diff = cv2.perspectiveTransform(p0[self.inliers], H) - p1[self.inliers]
        self.error = float(np.linalg.norm(diff.reshape(-1, 2), axis=1).mean())
        return H if self.error <= 2.0 else None

    def _correct(self, gray, H):
        """Undo the motion, compare with the reference and fix the small error left.
        Also brings back points that were hidden under a hand."""
        h, w = self.ref.shape
        flat = cv2.warpPerspective(gray, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.ref, flat, self.ref_pts, None, **LK)
        good = (ok.ravel() == 1) & (np.linalg.norm((q - self.ref_pts).reshape(-1, 2), axis=1) < 6)
        if good.sum() < self.min_points:
            return None
        cur = cv2.perspectiveTransform(q[good], H)
        H2 = self._fit(self.ref_pts[good], cur)
        if H2 is None:
            return None
        return H2, np.nonzero(good)[0][self.inliers], cur[self.inliers]

    def _lose(self):
        self.pts = None
        return None