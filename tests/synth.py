"""Synthetic word-search sheets, rotated/tilted on a wood-like background."""
import cv2, numpy as np, string

def make_sheet(n, seed=0, cell=60):
    rng = np.random.default_rng(seed)
    gw = n * cell
    W, H = gw + 240, gw + 460
    img = np.full((H, W, 3), 245, np.uint8)
    cv2.putText(img, "WORD SEARCH", (W // 2 - 150, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 4)
    x0 = y0 = 120
    cv2.rectangle(img, (x0 - 14, y0 - 14), (x0 + gw + 14, y0 + gw + 14), (0, 0, 0), 6)
    for r in range(n):
        for c in range(n):
            ch = string.ascii_uppercase[rng.integers(26)]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
            cv2.putText(img, ch, (x0 + c * cell + (cell - tw) // 2, y0 + r * cell + (cell + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 3)
    ty = y0 + gw + 80
    cv2.putText(img, "FIND THESE WORDS", (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    for i, wd in enumerate(["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE"]):
        cv2.putText(img, wd, (x0 + (i % 2) * 300, ty + 50 + (i // 2) * 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return img

def render(sheet, angle=0, tilt=0.0, scale=None, out=(1280, 720), noise=4, seed=1):
    rng = np.random.default_rng(seed)
    h, w = sheet.shape[:2]
    scale = scale or 0.95 * out[1] / float(np.hypot(w, h))
    ctr = np.array([out[0] / 2, out[1] / 2])
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - [w / 2, h / 2]
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = corners.copy()
    pts[:2, 0] *= (1 - tilt)           # perspective: far (top) edge shorter
    pts[:2, 1] *= (1 - tilt * 0.5)
    dst = (pts * scale) @ R.T + ctr
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst.astype(np.float32))
    bg = np.zeros((out[1], out[0], 3), np.uint8)
    bg[:] = (70, 120, 170)
    bg = cv2.add(bg, rng.integers(0, 25, bg.shape, dtype=np.uint8))
    warp = cv2.warpPerspective(sheet, M, out)
    mask = cv2.warpPerspective(np.full(sheet.shape[:2], 255, np.uint8), M, out)
    res = np.where(mask[..., None] > 0, warp, bg)
    res = np.clip(res.astype(np.float32) + rng.normal(0, noise, res.shape), 0, 255).astype(np.uint8)
    return res
