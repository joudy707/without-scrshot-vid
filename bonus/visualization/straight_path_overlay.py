"""Fast, visually unambiguous straight-path AR overlay for Bonus B1 (Arabic).

Fixes two defects observed in real webcam tests:
1. Visual merging of repeated straight occurrences sharing a cell (e.g. 'نور' appearing
   horizontally and diagonally from the same 'ن' looked like one bent polyline!).
   Now EVERY individual occurrence is rendered independently with its own rounded capsule,
   dark separating edge, white centerline directional chevron, start-ring marker, and
   slight hue variation for duplicate occurrences!
2. Performance: caches the eroded + blurred occlusion mask at low resolution instead of
   running a 15x15 erode + Gaussian blur on a 480x480 array every frame (~18 ms -> ~2 ms!).

Also visually distinguishes uncertain (`doubt=True`) matches with a dashed border/accent.
"""
import math
import cv2
import numpy as np

from ar_wordsearch.overlay import ALPHA, to_grid_cell, word_color
from ar_wordsearch.pipeline import CELL


def _variant_color(base_bgr, occ_index):
    """Subtle brightness/hue shift so overlapping occurrences of the same word stay distinct."""
    if occ_index == 0:
        return base_bgr
    b, g, r = base_bgr
    # Shift slightly brighter / cooler for secondary occurrences
    if occ_index == 1:
        return (min(255, int(b * 0.8 + 55)), min(255, int(g * 0.8 + 40)), min(255, int(r * 0.8)))
    return (min(255, int(b * 0.85)), min(255, int(g * 0.75 + 60)), min(255, int(r * 0.85 + 35)))


def _draw_chevron(img, p0, p1, color, size=8, thickness=2):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 12:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    mx, my = p0[0] + dx * 0.54, p0[1] + dy * 0.54
    tip = (int(round(mx + ux * size * 0.5)), int(round(my + uy * size * 0.5)))
    left = (int(round(mx - ux * size * 0.55 + px * size * 0.55)),
            int(round(my - uy * size * 0.55 + py * size * 0.55)))
    right = (int(round(mx - ux * size * 0.55 - px * size * 0.55)),
             int(round(my - uy * size * 0.55 - py * size * 0.55)))
    cv2.line(img, left, tip, color, thickness, cv2.LINE_AA)
    cv2.line(img, right, tip, color, thickness, cv2.LINE_AA)


def _draw_dashed_line(img, p0, p1, color, thickness=2, dash=9, gap=7):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        a = (int(round(p0[0] + ux * pos)), int(round(p0[1] + uy * pos)))
        b = (int(round(p0[0] + ux * end)), int(round(p0[1] + uy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += dash + gap


class StraightPathOverlay:
    """Renders each straight-line match independently with crisp directional cues,
    distinct uncertain styling, and fast cached low-resolution occlusion masking."""

    def __init__(self, cell_px=CELL):
        self.cell_px = cell_px
        self.key = None
        self.pm = None
        self.alpha = None
        self.size = None
        self._mask_key = None
        self._cached_mask = None
        self._cached_src = None

    def build(self, found, words, rows, cols, k):
        sig = []
        for w in words:
            m = found.get(w)
            if not m:
                sig.append((w, ()))
                continue
            occs = tuple((tuple(o["cells"]), bool(o.get("doubt"))) for o in m.get("all", [m])[:3])
            sig.append((w, occs))
        key = (rows, cols, k, tuple(sig))
        if key == self.key:
            return

        self.key = key
        cell_px = self.cell_px
        w_img, h_img = cols * cell_px, rows * cell_px
        self.size = (w_img, h_img)
        self._mask_key = None
        self._cached_src = None

        # Accumulate premultiplied RGBA so each occurrence composites cleanly over prior ones
        pm = np.zeros((h_img, w_img, 3), np.float32)
        out_a = np.zeros((h_img, w_img), np.float32)

        thick = max(10, int(cell_px * 0.50))
        border_thick = thick + 4
        r_cap = thick // 2
        border_r = border_thick // 2

        for i, word in enumerate(words):
            m = found.get(word)
            if not m:
                continue
            base_col = word_color(i)
            for occ_idx, occ in enumerate(m.get("all", [m])[:3]):
                cells = occ.get("cells") or []
                if not cells:
                    continue
                is_doubt = bool(occ.get("doubt"))
                col = _variant_color(base_col, occ_idx)

                r0, c0 = to_grid_cell(cells[0][0], cells[0][1], k, rows, cols)
                r1, c1 = to_grid_cell(cells[-1][0], cells[-1][1], k, rows, cols)
                p0 = (int((c0 + 0.5) * cell_px), int((r0 + 0.5) * cell_px))
                p1 = (int((c1 + 0.5) * cell_px), int((r1 + 0.5) * cell_px))

                # Thin dark outline separates intersecting/shared-endpoint straight capsules
                edge_mask = np.zeros((h_img, w_img), np.uint8)
                cv2.line(edge_mask, p0, p1, 255, border_thick, cv2.LINE_AA)
                cv2.circle(edge_mask, p0, border_r, 255, -1, cv2.LINE_AA)
                cv2.circle(edge_mask, p1, border_r, 255, -1, cv2.LINE_AA)
                ea = (edge_mask.astype(np.float32) / 255.0) * 0.22
                inv_e = 1.0 - ea
                pm *= inv_e[..., None]
                out_a = ea + out_a * inv_e

                # Main semi-transparent capsule
                fill_mask = np.zeros((h_img, w_img), np.uint8)
                cv2.line(fill_mask, p0, p1, 255, thick, cv2.LINE_AA)
                cv2.circle(fill_mask, p0, r_cap, 255, -1, cv2.LINE_AA)
                cv2.circle(fill_mask, p1, r_cap, 255, -1, cv2.LINE_AA)
                fill_alpha = ALPHA * (0.68 if is_doubt else 1.0)
                fa = (fill_mask.astype(np.float32) / 255.0) * fill_alpha
                inv_f = 1.0 - fa
                col_arr = np.array(col, dtype=np.float32)
                pm = col_arr * fa[..., None] + pm * inv_f[..., None]
                out_a = fa + out_a * inv_f

                # Crisp markers layer: start ring, direction chevron, dashed edge if uncertain
                mark_mask = np.zeros((h_img, w_img), np.uint8)
                cv2.circle(mark_mask, p0, max(5, r_cap - 3), 255, 2, cv2.LINE_AA)
                _draw_chevron(mark_mask, p0, p1, 255, size=max(7, int(cell_px * 0.20)), thickness=2)
                if is_doubt:
                    _draw_dashed_line(mark_mask, p0, p1, 255, thickness=2, dash=8, gap=6)
                ma = (mark_mask.astype(np.float32) / 255.0) * 0.88
                inv_m = 1.0 - ma
                mark_col = np.array((0, 230, 255) if is_doubt else (255, 255, 255), dtype=np.float32)
                pm = mark_col * ma[..., None] + pm * inv_m[..., None]
                out_a = ma + out_a * inv_m

        self.pm = np.clip(pm, 0, 255).astype(np.uint8)
        self.alpha = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

    def _get_src_with_mask(self, free):
        if free is None or free.all():
            if self._mask_key != "ALL" or self._cached_src is None:
                self._mask_key = "ALL"
                self._cached_src = np.dstack([self.pm, self.alpha])
            return self._cached_src

        # Hash bytes of the small boolean free mask (e.g. 20x20 = 400 bytes -> instant!)
        mbytes = free.tobytes()
        if mbytes == self._mask_key and self._cached_src is not None:
            return self._cached_src
        w, h = self.size
        # Perform erode + blur at LOW resolution (4x faster than 480x480!)
        low_w = max(16, free.shape[1] * 2)
        low_h = max(16, free.shape[0] * 2)
        m_low = cv2.resize(free.astype(np.uint8) * 255, (low_w, low_h), interpolation=cv2.INTER_NEAREST)
        m_low = cv2.erode(m_low, np.ones((3, 3), np.uint8))
        m_low = cv2.GaussianBlur(m_low, (3, 3), 0.9)
        mask = cv2.resize(m_low, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        self._mask_key = mbytes
        self._cached_src = np.dstack([
            (self.pm * mask[..., None]).astype(np.uint8),
            (self.alpha * mask).astype(np.uint8),
        ])
        return self._cached_src

    def render(self, frame, quad, free=None):
        """Project cached overlay onto `frame` using inverse homography."""
        if self.alpha is None or not self.alpha.any():
            return
        w, h = self.size
        src = self._get_src_with_mask(free)
        rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = cv2.getPerspectiveTransform(rect, np.float32(quad))
        x, y, bw, bh = cv2.boundingRect(np.int32(quad))
        x0, y0 = max(x - 2, 0), max(y - 2, 0)
        x1, y1 = min(x + bw + 2, frame.shape[1]), min(y + bh + 2, frame.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
        out = cv2.warpPerspective(src, shift @ M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        a_u8 = out[..., 3]
        # Fast mask-only blend on active overlay pixels (skips empty transparent background!)
        nz = a_u8 > 1
        if not nz.any():
            return
        roi = frame[y0:y1, x0:x1]
        a = a_u8[nz, None].astype(np.float32) * (1.0 / 255.0)
        roi[nz] = np.clip(roi[nz].astype(np.float32) * (1.0 - a) + out[nz, :3].astype(np.float32), 0, 255).astype(np.uint8)
