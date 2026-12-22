"""T3 - letter reader: Connected Components + Template Matching."""
import os
import cv2
import numpy as np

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
    """Same numbers as np.percentile(img, qs) for a uint8 image, but from a 256-bin histogram
    (no sorting of 14400 pixels)."""
    cum = np.cumsum(np.bincount(img.ravel(), minlength=256))
    out = []
    for q in qs:
        pos = (img.size - 1) * q / 100.0
        lo = int(pos)
        a = np.searchsorted(cum, lo, side="right")
        b = np.searchsorted(cum, min(lo + 1, img.size - 1), side="right")
        out.append(a + (b - a) * (pos - lo))
    return out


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


def _pick(ink):
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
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


def remove_background(gray):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k), (5, 5), 0)
    return cv2.divide(gray, bg, scale=220)


class LetterReader:
    def __init__(self, path=None, use_holes=False):
        path = path or os.path.join(os.path.dirname(__file__), "templates.npz")
        data = np.load(path)
        k = np.ones((2, 2), np.uint8)
        self.labels, self.holes, images = [], [], []
        for t, ch in zip(data["images"], data["labels"]):
            for v in (t, cv2.dilate(t, k), cv2.erode(t, k), cv2.GaussianBlur(t, (7, 7), 0)):
                images.append(v)
                self.labels.append(str(ch))
                self.holes.append(count_holes(t))
        self.matrix = self._unit(images)
        self.letters = list(dict.fromkeys(self.labels))          # unique letters, in file order
        self.lidx = np.array([self.letters.index(l) for l in self.labels])   # letter id of every template row
        self.use_holes = use_holes

    @staticmethod
    def _unit(images):
        v = np.asarray(images, np.float32).reshape(len(images), -1)
        v = v - v.mean(1, keepdims=True)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)

    def read_cell(self, cell):
        mask = extract_letter(cell)
        if mask is None:
            return []
        img = normalize(mask)
        scores = self.matrix @ self._unit([img])[0]
        if self.use_holes:
            h = count_holes(img)
            scores = scores - 0.03 * np.abs(np.array(self.holes) - h)
        per = np.full(len(self.letters), -1.0, np.float32)
        np.maximum.at(per, self.lidx, scores)                 # best template (any font or variant) per letter
        order = np.argsort(-per, kind="stable")[:3]
        top = [(self.letters[i], float(per[i])) for i in order]
        if top[0][0] in "BP" and looks_like_r(mask):
            r = ("R", top[0][1])
            top = [r] + [t for t in top if t[0] != "R"][:2]
        if top[0][0] == "B" and not has_middle_bar(mask):
            top = [("D", top[0][1])] + [t for t in top if t[0] != "D"][:2]
        return top

    def read_grid(self, warped, cell_px=48):
        warped = remove_background(warped)
        rows, cols = warped.shape[0] // cell_px, warped.shape[1] // cell_px
        return [[self.read_cell(warped[r * cell_px:(r + 1) * cell_px,
                                       c * cell_px:(c + 1) * cell_px])
                 for c in range(cols)] for r in range(rows)]
