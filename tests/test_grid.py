import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np
from ar_wordsearch.grid import detect_grid, order_corners, GridResult
from synth import make_sheet, render

def test_sizes_and_rotations():
    bad = []
    for n in (8, 10, 12, 14, 16):
        sheet = make_sheet(n, seed=n)
        for ang in (0, 45, 90, 180, 200):
            for tilt in (0.0, 0.15):
                r = detect_grid(render(sheet, ang, tilt))
                if not (r.found and r.rows == n and r.cols == n):
                    bad.append((n, ang, tilt, r.found, r.rows, r.cols, round(r.score, 2), r.reason))
    assert not bad, bad

def test_rejection():
    blank = np.full((720, 1280, 3), 120, np.uint8)
    assert not detect_grid(blank).found
    page = np.full((720, 1280, 3), 70, np.uint8)
    cv2.rectangle(page, (300, 30), (980, 690), (245, 245, 245), -1)
    for i in range(16):
        cv2.putText(page, "THIS IS A PAGE OF NORMAL TEXT", (330, 80 + i * 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    assert not detect_grid(page).found

def test_neighbors_and_centers():
    r = detect_grid(render(make_sheet(12, 3), 30, 0.1))
    assert r.found
    assert len(r.neighbors(5, 6)) == 8 and len(r.neighbors(0, 0)) == 3
    assert r.centers_img.shape == (12, 12, 2)
    # centre of cell (0,0) must be inside the quad
    assert cv2.pointPolygonTest(r.quad.astype(np.float32), tuple(map(float, r.centers_img[0, 0])), False) > 0

def test_corner_order_rotation_stable():
    q = np.float32([[10, 10], [100, 20], [95, 90], [5, 80]])
    o = order_corners(q)
    for k in range(4):
        assert np.allclose(order_corners(np.roll(q, k, 0)), o)

def test_scale_invariance():
    """Professor's point: first normalise the scale -> any paper/letter size works."""
    sh = make_sheet(10, 3)[60:780]                  # grid centred in the crop
    for frac in (0.4, 0.55, 0.7, 0.85):             # grid height / image height
        r = detect_grid(render(sh, 15, 0.05, scale=frac * 720 / 640))
        assert r.found and r.rows == 10 and r.cols == 10, (frac, r.reason, r.rows, r.cols)
        assert r.cell_img_px > 15

def test_too_small_is_rejected_not_miscounted():
    sh = make_sheet(12, 3)[60:780]
    r = detect_grid(render(sh, 0, 0.0, scale=0.2 * 720 / 640))   # tiny grid
    assert (not r.found) or (r.rows == 12 and r.cols == 12)

def test_big_letters_paper_is_stable():
    """Real photo of the paper with big letters / pale frame: small changes (zoom, rotation,
    shift, brightness, blur, noise) must not make the detection drop out."""
    clean = cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "big_paper.png"))
    H, W = clean.shape[:2]
    rng = np.random.default_rng(0)
    ok = 0; N = 40
    for _ in range(N):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-8, 8), rng.uniform(0.92, 1.12))
        M[:, 2] += rng.uniform(-15, 15, 2)
        img = cv2.warpAffine(clean, M, (W, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        img *= rng.uniform(0.8, 1.15)
        sig = rng.uniform(0, 1.4)
        if sig > 0.2:
            img = cv2.GaussianBlur(img, (0, 0), sig)
        img += rng.normal(0, rng.uniform(2, 9), img.shape)
        r = detect_grid(np.clip(img, 0, 255).astype(np.uint8))
        ok += bool(r.found and r.rows == 10 and r.cols == 10)
    assert ok / N >= 0.9, ok / N

def test_random_sweep():
    rng = np.random.default_rng(0); N = 60; ok = 0
    for i in range(N):
        n = int(rng.integers(8, 17))
        r = detect_grid(render(make_sheet(n, i), float(rng.uniform(0, 360)), float(rng.uniform(0, 0.3)),
                               noise=float(rng.uniform(2, 10)), seed=i))
        ok += bool(r.found and r.rows == n and r.cols == n)
    assert ok / N >= 0.95, ok / N

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)