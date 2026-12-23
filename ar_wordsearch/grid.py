"""T2 - Grid detection, perspective transform, row/column counting, cell map.

Public API:
    detect_grid(frame_bgr) -> GridResult      (found=False means "no grid")
    draw_overlay(frame, result) -> frame copy  (debug drawing)

Pipeline (all classical CV):
 1. Downscale, adaptive threshold, contours -> convex quadrilaterals.
 2. Score every quad by "does it contain regular rows/columns of letters"
    (not by area), keep the best.  Paper edge is rejected this way.
 3. Order corners (clockwise, start = top-left-most), refine sub-pixel on full-res.
 4. Warp, remove frame/cell lines, projection profiles -> rows & cols.
 5. Final tight homography H (image -> square-cell grid) and its inverse.
 6. Cell map: row/col, centre in image (via H^-1), 8 neighbours.
"""
import copy
from dataclasses import dataclass, field
import time
import cv2
import numpy as np

MIN_N, MAX_N = 8, 16
MIN_CELL_IMG_PX = 15.0   # below this the letters are too small to read -> report 'no grid'
# (d_row, d_col) for the eight neighbours
DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ----------------------------------------------------------------- result
@dataclass
class GridResult:
    found: bool = False
    reason: str = ""
    score: float = 0.0
    rows: int = 0
    cols: int = 0
    cell_px: int = 48
    frame_quad: np.ndarray = None   # detected frame corners (image coords)
    quad: np.ndarray = None         # tight grid corners (image coords)
    H: np.ndarray = None            # image -> warped grid
    Hinv: np.ndarray = None         # warped grid -> image
    warped: np.ndarray = None       # gray, size (cols*cell, rows*cell)
    centers_warp: np.ndarray = None  # (rows, cols, 2)
    centers_img: np.ndarray = None   # (rows, cols, 2)
    ms: float = 0.0
    cell_img_px: float = 0.0        # cell size in the camera image (pixels) - T4 measures the minimum
    held: bool = False              # True = reused from an earlier frame (detection dropped out)
    _nmap: dict = field(default_factory=dict, repr=False)

    def neighbors(self, r, c):
        """Up to 8 neighbours (row, col) of cell (r, c), in DIRS8 order."""
        return [(r + dr, c + dc) for dr, dc in DIRS8
                if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols]

    def neighbor_map(self):
        """dict {(r, c): [(r2, c2), ...]} for every cell."""
        if not self._nmap:
            self._nmap = {(r, c): self.neighbors(r, c)
                          for r in range(self.rows) for c in range(self.cols)}
        return self._nmap

    def cell_image(self, r, c, pad=0):
        s = self.cell_px
        y0, y1 = max(r * s - pad, 0), min((r + 1) * s + pad, self.warped.shape[0])
        x0, x1 = max(c * s - pad, 0), min((c + 1) * s + pad, self.warped.shape[1])
        return self.warped[y0:y1, x0:x1]


# ----------------------------------------------------------------- lighting
def flatten(gray):
    """Background normalization: estimate the paper brightness (closing removes the
    thin dark strokes, then blur) and divide by it -> shadows/gradients disappear."""
    k = max(9, int(0.03 * gray.shape[1]) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (k | 1, k | 1), 0)
    return cv2.divide(gray, bg, scale=220)


# ----------------------------------------------------------------- scale normalization
CELL_OK = (14.0, 30.0)   # cell size (px at working resolution) that the detector is tuned for
CELL_GOAL = (18.0, 24.0) # where we bring too-small / too-large cells


def estimate_cell_size(gray):
    """Grid cell size (px) in `gray`: median distance from each letter-like blob to its
    3rd-nearest neighbour (robust to letters split into fragments). None if too few blobs."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    n, _, st, cen = cv2.connectedComponentsWithStats(th, connectivity=8)
    if n < 2:
        return None
    w, h, a = st[:, 2], st[:, 3], st[:, 4]
    ok = (a >= 8) & (h >= 4) & (h <= 90) & (w >= 2) & (w < 2.5 * h) & (h < 4 * w) \
        & (a <= 0.02 * gray.shape[0] * gray.shape[1])
    ok[0] = False
    if ok.sum() < 30:
        return None
    C = cen[ok]
    if len(C) > 500:
        C = C[np.random.default_rng(0).choice(len(C), 500, replace=False)]
    D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    return float(np.median(np.sort(D, axis=1)[:, 2]))


# ----------------------------------------------------------------- geometry
def order_corners(pts):
    """Clockwise order (screen coords), starting from the corner with min x+y.
    Deterministic for any rotation of the paper."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)


def align_to_previous(pts, prev):
    """For tracking (T4): cyclic-shift pts so corner i is nearest to prev[i]."""
    pts, prev = np.asarray(pts, np.float32), np.asarray(prev, np.float32)
    best = min(range(4), key=lambda k: np.linalg.norm(np.roll(pts, -k, 0) - prev))
    return np.roll(pts, -best, 0)


def refine_corners(gray, quad, win=5):
    """Sub-pixel corner refinement; falls back to input if it moves too far."""
    pts = np.asarray(quad, np.float32).reshape(-1, 1, 2).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        ref = cv2.cornerSubPix(gray, pts.copy(), (win, win), (-1, -1), crit)
    except cv2.error:
        return pts.reshape(4, 2)
    if np.linalg.norm(ref - pts, axis=2).max() > 4:
        return pts.reshape(4, 2)
    return ref.reshape(4, 2)


# ----------------------------------------------------------------- quads
def _edge_ink(dark, q, n=80):
    """Min over the 4 edges of the fraction of edge samples lying on ink."""
    t = np.linspace(0, 1, n)[:, None]
    h, w = dark.shape
    worst = 1.0
    for i in range(4):
        p = (q[i] + (q[(i + 1) % 4] - q[i]) * t).round().astype(int)
        v = dark[p[:, 1].clip(0, h - 1), p[:, 0].clip(0, w - 1)] > 0
        worst = min(worst, float(v.mean()))
    return worst


def find_quads(gray_small, min_area_frac=0.01, max_keep=12):
    """Convex quadrilateral candidates from contours (largest first)."""
    h, w = gray_small.shape
    g = cv2.GaussianBlur(gray_small, (3, 3), 0)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dark = cv2.dilate(th, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < min_area_frac * w * h or area > 0.98 * w * h:
            continue
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        q = order_corners(approx.reshape(4, 2))
        sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
        if min(sides) < 20 or max(sides) / min(sides) > 6:
            continue
        if _edge_ink(dark, q) < 0.85:      # a real frame/edge is a continuous dark line
            continue
        out.append((area, q))
    out.sort(key=lambda t: -t[0])
    kept = []
    for area, q in out:  # drop near-duplicates (outer/inner edge of a thick line)
        c = q.mean(0)
        if any(np.linalg.norm(c - k[1].mean(0)) < 0.02 * w and abs(area - k[0]) < 0.08 * k[0]
               for k in kept):
            continue
        kept.append((area, q))
        if len(kept) >= max_keep:
            break
    return [q for _, q in kept]



def _line_intersect(p1, d1, p2, d2):
    A = np.array([d1, -d2], np.float64).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, np.asarray(p2, np.float64) - np.asarray(p1, np.float64))
    return np.asarray(p1, np.float64) + t[0] * np.asarray(d1, np.float64)


def _max_area_quad(hull):
    """The 4 hull points that span the largest quadrilateral = the 4 corners of the grid
    (more reliable than approxPolyDP, which can pick an edge letter instead of a corner)."""
    P = hull.reshape(-1, 2).astype(np.float64)
    per = cv2.arcLength(hull, True)
    if len(P) > 28:                                   # thin the hull first (speed)
        P = cv2.approxPolyDP(hull, 0.004 * per, True).reshape(-1, 2).astype(np.float64)
    n = len(P)
    if n < 4:
        return None

    def tri(a, B, c):                                 # areas of triangles (a, B[i], c)
        return np.abs((B[:, 0] - a[0]) * (c[1] - a[1]) - (B[:, 1] - a[1]) * (c[0] - a[0])) / 2

    best, best_idx = -1.0, None
    for i in range(n):
        for k in range(i + 2, n):
            side1 = np.arange(i + 1, k)
            side2 = np.concatenate([np.arange(k + 1, n), np.arange(0, i)])
            if len(side1) == 0 or len(side2) == 0:
                continue
            a1, a2 = tri(P[i], P[side1], P[k]), tri(P[i], P[side2], P[k])
            tot = a1.max() + a2.max()
            if tot > best:
                best, best_idx = tot, (i, side1[a1.argmax()], k, side2[a2.argmax()])
    return None if best_idx is None else P[list(best_idx)]


def find_quads_fit(gray_small):
    """Fallback when the frame is not a clean closed contour (broken line, touching
    strokes, shadows): locate the cluster of letters, then FIT the four frame lines
    to the dark pixels around its sides and intersect them."""
    g = cv2.GaussianBlur(gray_small, (3, 3), 0)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 10)
    n, lab, st, cen = cv2.connectedComponentsWithStats(th, connectivity=8)
    w, h, a = st[:, 2], st[:, 3], st[:, 4]
    letter = (a >= 6) & (a <= 300) & (w >= 3) & (w <= 32) & (h >= 4) & (h <= 32) \
        & (w < 2.5 * h) & (h < 4 * w)
    letter[0] = False
    if letter.sum() < 30:
        return []
    lmask = (letter[lab]).astype(np.uint8) * 255
    idx = np.where(letter)[0]
    C = cen[idx]
    # cell size ~ median nearest-neighbour distance of letter centres
    Cs = C if len(C) <= 500 else C[np.random.default_rng(0).choice(len(C), 500, replace=False)]
    D = np.linalg.norm(Cs[:, None, :] - Cs[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    # 3rd-nearest neighbour: robust to letters split into fragments by blur/noise
    cell_nn = float(np.median(np.sort(D, axis=1)[:, min(2, D.shape[1] - 1)]))
    if len(C) <= 700:
        # keep only letters that sit on the grid LATTICE: estimate the two lattice vectors
        # (direction + spacing) from all letter pairs, then keep a letter only if it has a
        # neighbour at BOTH spacings. Title / word-list text matches at most one of them.
        DD = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)
        iu = np.triu_indices(len(C), 1)
        dl = DD[iu]
        sel = (dl > 0.7 * cell_nn) & (dl < 1.3 * cell_nn)   # axis neighbours only (no diagonals)
        vec = (C[iu[1]] - C[iu[0]])[sel]
        keep = None
        if len(vec) >= 40:
            ang = np.arctan2(vec[:, 1], vec[:, 0]) % np.pi
            ln = np.linalg.norm(vec, axis=1)
            hist = np.bincount((ang / np.pi * 36).astype(int) % 36, minlength=36).astype(float)
            hs = np.convolve(np.r_[hist[-1], hist, hist[0]], [1, 2, 1], mode="valid")
            t1 = int(np.argmax(hs))
            far = np.minimum(np.abs(np.arange(36) - t1), 36 - np.abs(np.arange(36) - t1)) >= 5
            if far.any() and hs[far].max() >= 0.3 * hs[t1]:
                t2 = int(np.arange(36)[far][np.argmax(hs[far])])
                basis = []
                for t in (t1, t2):
                    th0 = (t + 0.5) * np.pi / 36
                    dang = np.abs(((ang - th0 + np.pi / 2) % np.pi) - np.pi / 2)
                    m = dang < np.radians(15)
                    basis.append((th0, float(np.median(ln[m])) if m.sum() > 5 else None))
                if all(L_ is not None for _, L_ in basis):
                    keep = np.ones(len(C), bool)
                    Vall = C[None, :, :] - C[:, None, :]
                    angA = np.arctan2(Vall[..., 1], Vall[..., 0]) % np.pi
                    for th0, L_ in basis:
                        dang = np.abs(((angA - th0 + np.pi / 2) % np.pi) - np.pi / 2)
                        ok_ = (dang < np.radians(20)) & (DD > 0.7 * L_) & (DD < 1.35 * L_)
                        keep &= ok_.any(1)
        if keep is None:                      # lattice not found: fall back to 2-direction test
            near = (DD > 0.7 * cell_nn) & (DD < 1.6 * cell_nn)
            keep = np.zeros(len(C), bool)
            for i in range(len(C)):
                nb = np.where(near[i])[0]
                if len(nb) < 2:
                    continue
                V = C[nb] - C[i]
                V = V / np.linalg.norm(V, axis=1, keepdims=True)
                keep[i] = np.abs(V[:, None, 0] * V[None, :, 1] - V[:, None, 1] * V[None, :, 0]).max() > 0.55
        if keep.sum() >= 30:
            idx, C = idx[keep], C[keep]
    lk = np.zeros(n, bool)
    lk[idx] = True
    kmask = (lk[lab]).astype(np.uint8) * 255
    k = int(max(0.85 * cell_nn, 5)) | 1
    blobs = cv2.dilate(kmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    nb, lb, _, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    cx = np.clip(cen[idx, 0].round().astype(int), 0, lb.shape[1] - 1)
    cy = np.clip(cen[idx, 1].round().astype(int), 0, lb.shape[0] - 1)
    owner = lb[cy, cx]
    cnt = np.bincount(owner, minlength=nb)
    cnt[0] = 0
    best = int(np.argmax(cnt))
    if cnt[best] < 40:
        return []
    pts = cen[idx[owner == best]].astype(np.float32)
    hull = cv2.convexHull(pts)
    per = cv2.arcLength(hull, True)
    q4 = _max_area_quad(hull)
    quad0 = order_corners(q4) if q4 is not None else order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))
    nest = max(round(np.sqrt(cnt[best])), 3)
    cell = max(np.sqrt(cv2.contourArea(quad0.reshape(-1, 1, 2))) / max(nest - 1, 1), 4.0)

    # structure = dark pixels that are not letters (frame line, stray strokes)
    struct = cv2.bitwise_and(th, cv2.bitwise_not(cv2.dilate(lmask, np.ones((3, 3), np.uint8))))
    ys, xs = np.nonzero(struct)
    P = np.stack([xs, ys], 1).astype(np.float64)
    c0 = quad0.mean(0)
    lines = []
    for i in range(4):
        a_, b_ = quad0[i].astype(np.float64), quad0[(i + 1) % 4].astype(np.float64)
        d = b_ - a_
        L = np.linalg.norm(d)
        d /= L
        nrm = np.array([-d[1], d[0]])
        if np.dot(nrm, (a_ + b_) / 2 - c0) < 0:
            nrm = -nrm                                   # point outward
        off = 0.5 * cell
        pa = a_ + nrm * off
        rel = P - pa
        t = rel @ d
        dist = rel @ nrm
        sel = (np.abs(dist) < 0.4 * cell) & (t > -0.1 * L) & (t < 1.1 * L)
        pts_s = P[sel]
        predicted = (pa, d)       # where the letters say this frame side should be
        line = predicted
        if len(pts_s) >= 0.6 * L:
            fitted = None
            for _ in range(3):
                vx, vy, x0, y0 = cv2.fitLine(pts_s.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                dd = np.array([vx, vy], np.float64)
                pp = np.array([x0, y0], np.float64)
                res = np.abs((pts_s - pp) @ np.array([-dd[1], dd[0]]))
                inl = pts_s[res < 2.5]
                if len(inl) < 0.5 * L:
                    fitted = None
                    break
                fitted = (pp, dd)
                pts_s = inl
            if fitted is not None:
                pp_, dd_ = fitted
                mid = pa + d * (L / 2)                         # predicted side centre
                ang = np.degrees(np.arccos(min(1.0, abs(float(dd_ @ d)))))
                off_ = abs(float((mid - pp_) @ np.array([-dd_[1], dd_[0]])))
                if ang < 5.0 and off_ < 0.5 * cell:           # must agree with the letter lattice
                    line = fitted
        # a side whose frame line is faint / hidden keeps the letter-based prediction
        lines.append(line)
    corners = []
    for i in range(4):
        q = _line_intersect(*lines[i - 1], *lines[i])   # corner i = line(i-1) x line(i)
        if q is None:
            return []
        corners.append(q)
    quad = order_corners(np.array(corners, np.float32))
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2).astype(np.float32)):
        return []
    if np.abs(quad - quad0).max() > 2.5 * cell:       # fitted frame must stay near the letters
        return []
    return [quad]

# ----------------------------------------------------------------- analysis
def _warp_quad(gray, quad, long_side):
    q = order_corners(quad)
    top, bot = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    lef, rig = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    w, h = (top + bot) / 2, (lef + rig) / 2
    s = long_side / max(w, h)
    W, H = max(int(w * s), 64), max(int(h * s), 64)
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M0 = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(gray, M0, (W, H), flags=cv2.INTER_LINEAR), M0


def _letter_ink(warp):
    """Binary letters only (frame lines, cell lines and specks removed)."""
    H, W = warp.shape
    g = cv2.GaussianBlur(warp, (3, 3), 0)
    bs = max(15, (min(H, W) // 8) | 1)
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, bs, 10)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, W // 4), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, H // 4)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk)
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=2)
    letters = cv2.bitwise_and(ink, cv2.bitwise_not(lines))
    m = max(2, int(0.01 * min(H, W)))
    letters[:m], letters[-m:], letters[:, :m], letters[:, -m:] = 0, 0, 0, 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(letters, connectivity=8)
    if n < 11:
        return None, 0.0
    areas, hts = st[1:, cv2.CC_STAT_AREA], st[1:, cv2.CC_STAT_HEIGHT]
    med = np.median(areas)
    keep = np.zeros(n, bool)
    keep[1:] = (areas >= 0.2 * med) & (areas <= 8 * med)
    if keep.sum() < 17:
        return None, 0.0
    mh = np.median(hts[keep[1:]])
    same_h = np.mean((hts[keep[1:]] > 0.7 * mh) & (hts[keep[1:]] < 1.3 * mh))
    return (keep[lab].astype(np.uint8) * 255), float(same_h)


def _fit_axis(p):
    """Find cell count n, start and end of the grid along one axis by testing
    n in [MIN_N, MAX_N] and checking that cell boundaries fall in ink gaps
    while cell centres fall on ink (comb contrast)."""
    L = len(p)
    idx = np.where(p > 0.06 * p.max())[0]
    if len(idx) < 8:
        return None
    s, e = idx[0], idx[-1] + 1
    B = e - s
    c = np.concatenate([[0.0], np.cumsum(p)])

    def band(xs, w):
        lo = np.clip(np.rint(xs - w).astype(int), 0, L)
        hi = np.clip(np.rint(xs + w).astype(int) + 1, 0, L)
        return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)

    best = (-2.0, 0, 0.0, 0.0)
    gaps = np.arange(0.1, 0.61, 0.05)

    def band(xs, w):
        lo = np.clip(np.rint(xs - w).astype(int), 0, L)
        hi = np.clip(np.rint(xs + w).astype(int) + 1, 0, L)
        return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)

    for n in range(MIN_N, MAX_N + 1):
        # evaluate every gap fraction at once (same values as the old inner loop)
        pp = B / (n - gaps)                       # cell pitch (G,)
        x0 = s - gaps * pp / 2                    # grid start (G,)
        w = np.maximum(1.0, 0.07 * pp)            # band width (G,)
        k_b = np.arange(1, n)
        k_c = np.arange(n) + 0.5
        mb = band(x0[:, None] + k_b[None, :] * pp[:, None], w[:, None]).mean(axis=1)
        mc = band(x0[:, None] + k_c[None, :] * pp[:, None], w[:, None]).mean(axis=1)
        sc = (mc - mb) / (mc + mb + 1e-6)
        gi = int(np.argmax(sc))
        if sc[gi] > best[0]:
            best = (sc[gi], n, x0[gi], x0[gi] + n * pp[gi])
    return best  # (score, n, x_start, x_end)


def _analyze(gray, quad, long_side):
    warp, M0 = _warp_quad(gray, quad, long_side)
    clean, same_h = _letter_ink(warp)
    if clean is None or same_h < 0.5:
        return None
    fx = _fit_axis(clean.sum(0) / 255.0)
    fy = _fit_axis(clean.sum(1) / 255.0)
    if fx is None or fy is None:
        return None
    return dict(score=min(fx[0], fy[0]), cols=fx[1], rows=fy[1],
                x0=fx[2], x1=fx[3], y0=fy[2], y1=fy[3], M0=M0)


_ORIENTATION_READER = None


def _orientation_reader():
    """Load the template reader once; the old code rebuilt it on every detection."""
    global _ORIENTATION_READER
    if _ORIENTATION_READER is None:
        try:
            from .reader import LetterReader
            _ORIENTATION_READER = LetterReader()
        except (OSError, ValueError):
            _ORIENTATION_READER = False
    return _ORIENTATION_READER or None


def _canonical_letter_rotation(warped, cell_px):
    """Choose a canonical reading direction by template confidence, independent of camera rotation.

    Reading every cell four times made one detection take over a second. A 3x4 sample
    of cells across each rotation picks the same orientation and is ~10x faster.
    """
    reader = _orientation_reader()
    if reader is None:
        return 0
    sample_rows, sample_cols = 3, 4
    scores = []
    for k in range(4):
        view = np.ascontiguousarray(np.rot90(warped, k))
        rows, cols = view.shape[0] // cell_px, view.shape[1] // cell_px
        total, count = 0.0, 0
        for i in range(sample_rows):
            r = min(int((i + 0.5) * rows / sample_rows), rows - 1)
            for j in range(sample_cols):
                c = min(int((j + 0.5) * cols / sample_cols), cols - 1)
                options = reader.read_cell(view[r * cell_px:(r + 1) * cell_px,
                                                 c * cell_px:(c + 1) * cell_px])
                if options:
                    total += options[0][1]
                    count += 1
        scores.append(total / max(count, 1))
    return int(np.argmax(scores))


# ----------------------------------------------------------------- main
def detect_grid(frame, work_width=480, min_score=0.45, cell_px=48, refine=True, flat=None,
                min_cell_px=MIN_CELL_IMG_PX):
    """Detect the letter grid. Returns GridResult (found=False => no grid).
    flat=None: try the plain image first; if the result is weak (score < 0.8) also try
    with background normalization (shadows) and keep the better one."""
    if flat is not None:
        return _detect(frame, work_width, min_score, cell_px, refine, flat, True, min_cell_px)
    r = _detect(frame, work_width, min_score, cell_px, refine, False, True, min_cell_px)
    if r.found and r.score >= 0.8:
        return r
    r2 = _detect(frame, work_width, min_score, cell_px, refine, True, True, min_cell_px)
    best = r2 if (r2.found and (not r.found or r2.score > r.score)) else r
    best.ms = r.ms + r2.ms
    return best


def _detect(frame, work_width, min_score, cell_px, refine, flat, scale_norm=True,
            min_cell_px=MIN_CELL_IMG_PX):
    t0 = time.perf_counter()
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if flat:
        gray = flatten(gray)
    H0, W0 = gray.shape
    k = min(1.0, work_width / W0)
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
    if scale_norm:
        # FIRST STEP: unify the scale. Whatever the paper / font size, bring the letters
        # to a standard height so every later pixel parameter means the same thing.
        cs = estimate_cell_size(small)
        if cs and (cs < CELL_OK[0] or cs > CELL_OK[1]):     # only fix unusual sizes
            goal = CELL_GOAL[0] if cs < CELL_OK[0] else CELL_GOAL[1]
            k2 = float(np.clip(k * goal / cs, min(320.0 / W0, 1.0), 1.0))
            if abs(k2 - k) > 0.05 * k:
                k = k2
                small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) \
                    if k < 1 else gray

    def done(res):
        res.ms = (time.perf_counter() - t0) * 1000
        return res

    def evaluate(quads):
        best, best_q = None, None
        for q in quads:
            side = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]))
            a = _analyze(small, q, int(np.clip(side, 160, 800)))
            if a and (best is None or a["score"] > best["score"]):
                best, best_q = a, q
        return best, best_q

    best, best_q = evaluate(find_quads(small))
    if best is None or best["score"] < 0.9:             # not excellent: also try line fitting
        b2, q2 = evaluate(find_quads_fit(small))
        if b2 is not None and (best is None or b2["score"] > best["score"]):
            best, best_q = b2, q2
    if best is None or best["score"] < min_score:
        return done(GridResult(reason="no quad with regular rows/columns of letters",
                               score=0.0 if best is None else best["score"]))

    fq = best_q / k                                   # back to full resolution
    if refine:
        fq = refine_corners(gray, fq)
    fq = order_corners(fq)
    side = max(np.linalg.norm(fq[1] - fq[0]), np.linalg.norm(fq[3] - fq[0]))
    a = _analyze(gray, fq, int(np.clip(side, 300, 900)))
    if a is None or a["score"] < min_score:
        return done(GridResult(reason="full-res check failed",
                               score=0.0 if a is None else a["score"]))

    rows, cols = a["rows"], a["cols"]
    Wd, Hd = cols * cell_px, rows * cell_px
    src = np.float32([[a["x0"], a["y0"]], [a["x1"], a["y0"]],
                      [a["x1"], a["y1"]], [a["x0"], a["y1"]]])
    dst = np.float32([[0, 0], [Wd, 0], [Wd, Hd], [0, Hd]])
    S = cv2.getPerspectiveTransform(src, dst)
    Hm = S @ a["M0"]                                   # image -> cell grid
    Hinv = np.linalg.inv(Hm)
    warped = cv2.warpPerspective(gray, Hm, (Wd, Hd), flags=cv2.INTER_CUBIC)

    # Keep corner labels tied to the printed letter orientation, not the camera's top-left.
    rotation = _canonical_letter_rotation(warped, cell_px)
    if rotation:
        warped = np.ascontiguousarray(np.rot90(warped, rotation))
        R = np.eye(3, dtype=np.float64)
        width, height = Wd, Hd
        for _ in range(rotation):
            turn = np.array([[0, 1, 0], [-1, 0, width], [0, 0, 1]], np.float64)
            R = turn @ R
            width, height = height, width
        Hm = R @ Hm
        Hinv = np.linalg.inv(Hm)
        if rotation % 2:
            Wd, Hd = Hd, Wd
        rows, cols = warped.shape[0] // cell_px, warped.shape[1] // cell_px

    cw = np.array([[[(c + .5) * cell_px, (r + .5) * cell_px] for c in range(cols)]
                   for r in range(rows)], np.float32)
    ci = cv2.perspectiveTransform(cw.reshape(-1, 1, 2), Hinv).reshape(rows, cols, 2)
    quad = cv2.perspectiveTransform(dst.reshape(-1, 1, 2), Hinv).reshape(4, 2)

    side = lambda i, j: float(np.linalg.norm(quad[i] - quad[j]))
    cell_img = min((side(0, 1) + side(3, 2)) / 2 / cols, (side(0, 3) + side(1, 2)) / 2 / rows)
    if cell_img < min_cell_px:
        return done(GridResult(reason=f"cells too small ({cell_img:.0f}px) - move the paper closer",
                               score=a["score"]))

    return done(GridResult(found=True, score=a["score"], rows=rows, cols=cols, cell_img_px=cell_img,
                           cell_px=cell_px, frame_quad=fq, quad=quad, H=Hm, Hinv=Hinv,
                           warped=warped, centers_warp=cw, centers_img=ci))


# ----------------------------------------------------------------- stabilizer
class GridHold:
    """Simple anti-flicker for T2: if detection misses for a few frames, keep showing the
    last good grid (marked held=True). T4 replaces this with real tracking."""

    def __init__(self, max_hold=8):
        self.max_hold, self.last, self.miss = max_hold, None, 0

    def reset(self):
        self.last, self.miss = None, 0

    def update(self, res):
        if res.found:
            self.last, self.miss = res, 0
            return res
        self.miss += 1
        if self.last is not None and self.miss <= self.max_hold:
            h = copy.copy(self.last)
            h.held, h.ms = True, res.ms
            return h
        self.last = None
        return res


# ----------------------------------------------------------------- drawing
def _label(img, text, color):
    """Status text at the bottom-left (the app HUD uses the top-left), with outline.
    Outline and text share one thickness so they stay aligned."""
    x, y = 10, img.shape[0] - 15
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def draw_overlay(frame, res):
    out = frame.copy()
    if not res.found:
        _label(out, "NO GRID: " + res.reason, (0, 0, 255))
        return out
    col = (0, 255, 255) if res.held else (0, 255, 0)      # yellow = held from earlier frame
    cv2.polylines(out, [res.quad.astype(np.int32)], True, col, 2)
    s = res.cell_px
    for r in range(res.rows + 1):
        seg = np.float32([[[0, r * s]], [[res.cols * s, r * s]]])
        a, b = cv2.perspectiveTransform(seg, res.Hinv).reshape(2, 2)
        cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), (255, 160, 0), 1)
    for c in range(res.cols + 1):
        seg = np.float32([[[c * s, 0]], [[c * s, res.rows * s]]])
        a, b = cv2.perspectiveTransform(seg, res.Hinv).reshape(2, 2)
        cv2.line(out, tuple(a.astype(int)), tuple(b.astype(int)), (255, 160, 0), 1)
    for i, p in enumerate(res.quad):
        cv2.circle(out, tuple(p.astype(int)), 6, (0, 0, 255), -1)
        cv2.putText(out, str(i), tuple((p + 8).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    _label(out, f"grid {res.rows}x{res.cols}  score {res.score:.2f}  {res.ms:.0f} ms"
                + ("  (held)" if res.held else ""), col)
    return out
