"""T6 - letter reader using scratch morphology, components and NCC."""
import os

import cv2
import numpy as np

from .components import connected_components
from .morphology import closing, dilate, erode
from .template_match import ncc_score_matrix

SIZE = 32


def normalize(mask):
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = (SIZE - 4) / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((SIZE, SIZE), np.uint8)
    y, x = (SIZE - nh) // 2, (SIZE - nw) // 2
    out[y:y + nh, x:x + nw] = crop
    return cv2.GaussianBlur(out, (3, 3), 0)


def _pcts(img, qs):
    cum = np.cumsum(np.bincount(img.ravel(), minlength=256))
    out = []
    for q in qs:
        pos = (img.size - 1) * q / 100.0
        lo = int(pos)
        a = np.searchsorted(cum, lo, side="right")
        b = np.searchsorted(cum, min(lo + 1, img.size - 1), side="right")
        out.append(a + (b - a) * (pos - lo))
    return out


def remove_background(cell):
    k = 15
    y, x = np.ogrid[:k, :k]
    r = k // 2
    kernel = ((x - r) ** 2 + (y - r) ** 2 <= r * r).astype(np.uint8)
    bg = closing(cell, kernel)
    bg = cv2.GaussianBlur(bg, (5, 5), 0)
    return cv2.divide(cell, bg, scale=220)


def _pick(ink):
    n, lab, st, cen = connected_components(ink, connectivity=8)
    H, W = ink.shape
    good = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        line = (w > 0.9 * W and h < 0.15 * H) or (h > 0.9 * H and w < 0.15 * W)
        central = 0.15 * W < cen[i][0] < 0.85 * W and 0.15 * H < cen[i][1] < 0.85 * H
        if area >= 0.005 * W * H and central and not line:
            good.append(i)
    if not good:
        return None
    main = max(good, key=lambda i: st[i, 4])
    good = [i for i in good if st[i, 4] >= 0.15 * st[main, 4]]
    keep = np.zeros(n, np.uint8)
    keep[good] = 255
    return keep[lab]


def extract_letter(cell):
    if cell is None or cell.ndim < 2 or cell.shape[0] < 12 or cell.shape[1] < 12:
        return None
    m = cell.shape[0] // 12
    crop = cell[m:-m, m:-m]
    if crop.size == 0:
        return None
    roi = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    roi = cv2.GaussianBlur(roi, (3, 3), 0)
    p2, p98 = _pcts(roi, (2, 98))
    if p98 - p2 < 25:
        return None
    roi = cv2.addWeighted(roi, 2.5, cv2.GaussianBlur(roi, (0, 0), 4), -1.5, 0)
    otsu, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = _pcts(roi, (2,))[0]
    _, ink = cv2.threshold(roi, dark + 0.85 * (otsu - dark), 255, cv2.THRESH_BINARY_INV)
    return _pick(ink)


def count_holes(img):
    b = cv2.copyMakeBorder((img > 100).astype(np.uint8) * 255, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    _, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return 0 if hier is None else int(sum(h[3] >= 0 for h in hier[0]))


def looks_like_r(mask):
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    bottom = crop[int(0.88 * h):].max(axis=0) > 0
    left = bottom[:max(1, int(0.3 * w))].mean()
    middle = bottom[int(0.4 * w):int(0.6 * w) + 1].mean()
    right = bottom[int(0.7 * w):].mean()
    return left > 0.3 and right > 0.3 and middle < 0.2


def has_middle_bar(mask):
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    h, w = crop.shape
    mid = crop[int(0.4 * h):int(0.62 * h) + 1, int(0.35 * w):int(0.65 * w) + 1]
    return mid.mean(axis=1).max() >= 0.7


class T6LetterReader:
    def __init__(self, path=None):
        path = path or os.path.join(os.path.dirname(__file__), "templates.npz")
        data = np.load(path)
        kernel = np.ones((3, 3), np.uint8)
        self.labels, self.holes, images = [], [], []
        for t, ch in zip(data["images"], data["labels"]):
            for v in (t, dilate(t, kernel), erode(t, kernel), cv2.GaussianBlur(t, (7, 7), 0)):
                images.append(v)
                self.labels.append(str(ch))
                self.holes.append(count_holes(t))
        v = np.asarray(images, np.float32).reshape(len(images), -1)
        v = v - v.mean(1, keepdims=True)
        self.matrix = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
        self.letters = list(dict.fromkeys(self.labels))
        self.lidx = np.array([self.letters.index(l) for l in self.labels])

    def read_cell(self, cell):
        mask = extract_letter(remove_background(cell))
        if mask is None:
            return []
        img = normalize(mask)
        scores = ncc_score_matrix(img, self.matrix)
        per = np.full(len(self.letters), -1.0, np.float32)
        np.maximum.at(per, self.lidx, scores)
        order = np.argsort(-per, kind="stable")[:3]
        top = [(self.letters[i], float(per[i])) for i in order]
        if top[0][0] in "BP" and looks_like_r(mask):
            top = [("R", top[0][1])] + [t for t in top if t[0] != "R"][:2]
        if top[0][0] == "B" and not has_middle_bar(mask):
            top = [("D", top[0][1])] + [t for t in top if t[0] != "D"][:2]
        return top

    def read_grid(self, warped, cell_px):
        rows, cols = warped.shape[0] // cell_px, warped.shape[1] // cell_px
        return [[self.read_cell(warped[r * cell_px:(r + 1) * cell_px,
                                       c * cell_px:(c + 1) * cell_px])
                 for c in range(cols)] for r in range(rows)]
