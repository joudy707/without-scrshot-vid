"""T6 - homography from scratch (normalized DLT + RANSAC)."""
import numpy as np


def normalize_points(pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    center = pts.mean(axis=0)
    mean_dist = np.linalg.norm(pts - center, axis=1).mean()
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array([[scale, 0.0, -scale * center[0]],
                  [0.0, scale, -scale * center[1]],
                  [0.0, 0.0, 1.0]])
    return (pts - center) * scale, T


def dlt_homography(src, dst):
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 point pairs")
    sn, Ts = normalize_points(src)
    dn, Td = normalize_points(dst)
    A = np.zeros((2 * len(src), 9), dtype=np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(sn, dn)):
        A[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]
    _, _, vt = np.linalg.svd(A)
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    if abs(H[2, 2]) > 1e-12:
        return H / H[2, 2]
    return H / np.linalg.norm(H)


def apply_homography(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.column_stack([pts, np.ones(len(pts))])
    q = p @ np.asarray(H, dtype=np.float64).T
    return q[:, :2] / q[:, 2:3]


def reprojection_error(H, src, dst):
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    return np.linalg.norm(apply_homography(H, src) - dst, axis=1)


def ransac_homography(src, dst, thresh=3.0, max_iters=2000, confidence=0.999, seed=0):
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    n = len(src)
    if n < 4 or len(dst) != n:
        return None, None
    rng = np.random.default_rng(seed)
    best_H, best_count, need, it = None, 0, max_iters, 0
    while it < min(need, max_iters):
        it += 1
        idx = rng.choice(n, 4, replace=False)
        p = src[idx]
        e1, e2, e3 = p[1] - p[0], p[2] - p[0], p[3] - p[0]
        if min(abs(e1[0] * e2[1] - e1[1] * e2[0]),
               abs(e1[0] * e3[1] - e1[1] * e3[0]),
               abs(e2[0] * e3[1] - e2[1] * e3[0])) < 1e-6:
            continue
        H = dlt_homography(src[idx], dst[idx])
        inl = reprojection_error(H, src, dst) <= thresh
        count = int(inl.sum())
        if count > best_count:
            best_H, best_count = H, count
            ratio = count / n
            if ratio >= 1.0:
                need = 1
            elif ratio > 0.0:
                good = ratio ** 4
                need = int(np.ceil(np.log(1.0 - confidence) / np.log(max(1.0 - good, 1e-12))))
    if best_H is None or best_count < 4:
        return None, None
    inl = reprojection_error(best_H, src, dst) <= thresh
    H = dlt_homography(src[inl], dst[inl])
    return H, inl
