"""T5 - coloured word lines drawn on the warped grid, then projected onto the camera frame."""
import cv2
import numpy as np

from .pipeline import CELL

PALETTE = [(60, 76, 231), (60, 180, 75), (255, 144, 30), (0, 165, 255), (200, 80, 160),
           (200, 200, 0), (30, 105, 210), (120, 220, 120), (90, 90, 255), (210, 150, 90),
           (0, 215, 255), (180, 105, 255), (140, 180, 20)]       # BGR, one colour per word
ALPHA = 0.55


def word_color(index):
    return PALETTE[index % len(PALETTE)]


def to_grid_cell(r, c, k, rows, cols):
    """A cell of the rotated grid (the one the reader used) -> the same cell in the warped grid."""
    index = np.arange(rows * cols).reshape(rows, cols)
    return divmod(int(np.rot90(index, k)[r, c]), cols)


class Overlay:
    """Layer in grid coordinates. It is redrawn only when the results change."""

    def __init__(self):
        self.key, self.pm, self.alpha, self.size = None, None, None, None

    def build(self, found, words, rows, cols, k):
        key = (rows, cols, k, tuple((w, tuple(sorted(tuple(m["cells"]) for m in (found[w]["all"][:3] if found[w] else []))))
                                    for w in words))
        if key == self.key:
            return
        self.key, self.size = key, (cols * CELL, rows * CELL)
        color = np.zeros((rows * CELL, cols * CELL, 3), np.uint8)
        alpha = np.zeros((rows * CELL, cols * CELL), np.uint8)
        thick = int(CELL * 0.6)
        for i, word in enumerate(words):
            if not found.get(word):
                continue
            layer = np.zeros_like(alpha)
            for m in found[word]["all"][:3]:                   # a repeated word: draw every place
                pts = []
                for r, c in (m["cells"][0], m["cells"][-1]):
                    r0, c0 = to_grid_cell(r, c, k, rows, cols)
                    pts.append((int((c0 + 0.5) * CELL), int((r0 + 0.5) * CELL)))
                cv2.line(layer, pts[0], pts[1], 255, thick, cv2.LINE_AA)
                for p in pts:                                  # round ends
                    cv2.circle(layer, p, thick // 2, 255, -1, cv2.LINE_AA)
            color[layer > 0] = word_color(i)
            alpha = np.maximum(alpha, layer)
        self.pm = (color.astype(np.float32) * alpha[..., None] / 255).astype(np.uint8)
        self.alpha = alpha

    def render(self, frame, quad, free):
        """Project the layer onto the frame with the grid corners. `free` = rows x cols boolean,
        False for cells covered by a hand: nothing is drawn there."""
        if self.alpha is None or not self.alpha.any():
            return
        w, h = self.size
        mask = cv2.resize(free.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = cv2.erode(mask, np.ones((15, 15), np.uint8))   # new: stop a bit before the hand
        mask = cv2.GaussianBlur(mask, (0, 0), CELL * 0.12).astype(np.float32) / 255
        src = np.dstack([(self.pm * mask[..., None]).astype(np.uint8),
                         (self.alpha * mask).astype(np.uint8)])
        rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = cv2.getPerspectiveTransform(rect, np.float32(quad))
        x, y, bw, bh = cv2.boundingRect(np.int32(quad))
        x0, y0 = max(x - 2, 0), max(y - 2, 0)
        x1, y1 = min(x + bw + 2, frame.shape[1]), min(y + bh + 2, frame.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
        out = cv2.warpPerspective(src, shift @ M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        a = out[..., 3:4].astype(np.float32) / 255 * ALPHA
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = (roi * (1 - a) + out[..., :3].astype(np.float32) * ALPHA).astype(np.uint8)


def status_bar(frame, words, found, state, fps, put_text):
    """Bar on the frame itself: found words in their line colour, missing words in grey."""
    h, w = frame.shape[:2]
    x, y, rows = 10, 0, []
    items = []
    for i, word in enumerate(words):
        ok = bool(found.get(word))
        label = word + ("?" if ok and found[word]["doubt"] else "")
        items.append((label, ok, word_color(i)))
    lines, cur, width = [], [], 10
    for it in items:
        need = 28 + 12 * len(it[0])
        if width + need > w - 170 and cur:
            lines.append(cur)
            cur, width = [], 10
        cur.append(it)
        width += need
    lines.append(cur)
    row = 30                                               # height of one row
    bar_h = 16 + row * max(len(lines), 2)                  # always room for state + FPS
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    for n, line in enumerate(lines):
        x, y = 10, h - bar_h + 28 + row * n
        for label, ok, color in line:
            if ok:
                cv2.rectangle(frame, (x, y - 12), (x + 16, y + 2), color, -1)
                put_text(frame, label, (x + 22, y), (255, 255, 255), 0.55)
            else:
                put_text(frame, label, (x + 22, y), (150, 150, 150), 0.55)
                cv2.line(frame, (x + 20, y - 5), (x + 22 + 11 * len(label), y - 5), (150, 150, 150), 1)
                cv2.rectangle(frame, (x, y - 12), (x + 16, y + 2), (110, 110, 110), 1)
            x += 28 + 12 * len(label)
    put_text(frame, f"{state}", (w - 160, h - bar_h + 28), (0, 255, 255), 0.6)
    put_text(frame, f"FPS {fps:.0f}", (w - 160, h - bar_h + 28 + row), (0, 255, 0), 0.6)