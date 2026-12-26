"""Bonus B2 visualization: free-path polylines with numbered markers, arrows, and path cycling.

Reuses `ar_wordsearch.overlay` (`to_grid_cell`, `word_color`, `ALPHA`) and
`ar_wordsearch.pipeline.CELL` without modifying any core module.
"""
import math
import cv2
import numpy as np

from ar_wordsearch.overlay import ALPHA, to_grid_cell, word_color
from ar_wordsearch.pipeline import CELL


class FreePathOverlay:
    """Draws multi-segment rounded polylines passing through cell centers in traversal
    order, with directional arrows and start/end numbering, then warps them onto the
    live camera frame using inverse homography and occlusion masking (like T5)."""

    def __init__(self, cell_px=CELL):
        self.cell_px = cell_px
        self.key = None
        self.pm = None
        self.alpha = None
        self.size = None
        self.path_indices = {}  # {word: active_path_index}

    def reset_indices(self):
        self.path_indices.clear()
        self.key = None

    def get_active_index(self, word, found):
        m = found.get(word)
        if not m:
            return 0
        paths = m.get("all") or [m]
        return self.path_indices.get(word, 0) % len(paths)

    def cycle_next(self, words, found):
        """Advance to the next valid alternative path for words with multiple paths.

        Returns a dict {word: (new_index_1based, total_paths)} for words that cycled.
        """
        cycled = {}
        for w in words:
            m = found.get(w)
            if not m:
                continue
            paths = m.get("all") or [m]
            if len(paths) > 1:
                nxt = (self.path_indices.get(w, 0) + 1) % len(paths)
                self.path_indices[w] = nxt
                cycled[w] = (nxt + 1, len(paths))
        if cycled:
            self.key = None  # force redraw
        return cycled

    def active_path_label(self, word, found):
        m = found.get(word)
        if not m:
            return ""
        paths = m.get("all") or [m]
        if len(paths) <= 1:
            return ""
        idx = self.get_active_index(word, found) + 1
        suffix = "+" if m.get("truncated") else ""
        return f" [{idx}/{len(paths)}{suffix}]"

    @staticmethod
    def _draw_arrow_chevron(img, p0, p1, color, size=8, thickness=2):
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 10:
            return
        ux, uy = dx / length, dy / length
        # Place arrowhead slightly past the segment midpoint
        mx = p0[0] + dx * 0.56
        my = p0[1] + dy * 0.56
        px, py = -uy, ux
        tip = (int(round(mx + ux * size * 0.5)), int(round(my + uy * size * 0.5)))
        left = (int(round(mx - ux * size * 0.6 + px * size * 0.55)),
                int(round(my - uy * size * 0.6 + py * size * 0.55)))
        right = (int(round(mx - ux * size * 0.6 - px * size * 0.55)),
                 int(round(my - uy * size * 0.6 - py * size * 0.55)))
        cv2.line(img, left, tip, color, thickness, cv2.LINE_AA)
        cv2.line(img, right, tip, color, thickness, cv2.LINE_AA)

    def build(self, found, words, rows, cols, k):
        cell_px = self.cell_px
        active_sel = []
        for w in words:
            m = found.get(w)
            if not m:
                active_sel.append((w, ()))
                continue
            paths = m.get("all") or [m]
            idx = self.path_indices.get(w, 0) % len(paths)
            active_sel.append((w, tuple(paths[idx]["cells"])))
        key = (rows, cols, k, tuple(active_sel))
        if key == self.key:
            return

        self.key = key
        self.size = (cols * cell_px, rows * cell_px)
        w_img, h_img = self.size
        color = np.zeros((h_img, w_img, 3), np.uint8)
        alpha = np.zeros((h_img, w_img), np.uint8)
        # Crisp markers layer rendered at higher opacity so start/end numbers stay readable
        badge_color = np.zeros((h_img, w_img, 3), np.uint8)
        badge_alpha = np.zeros((h_img, w_img), np.uint8)

        thick = max(8, int(cell_px * 0.48))
        badge_r = max(7, int(cell_px * 0.23))

        for i, word in enumerate(words):
            m = found.get(word)
            if not m:
                continue
            paths = m.get("all") or [m]
            idx = self.path_indices.get(word, 0) % len(paths)
            cells = paths[idx]["cells"]
            if not cells:
                continue

            pts = []
            for r, c in cells:
                r0, c0 = to_grid_cell(r, c, k, rows, cols)
                pts.append((int((c0 + 0.5) * cell_px), int((r0 + 0.5) * cell_px)))

            layer = np.zeros((h_img, w_img), np.uint8)
            for s in range(len(pts) - 1):
                cv2.line(layer, pts[s], pts[s + 1], 255, thick, cv2.LINE_AA)
            for p in pts:
                cv2.circle(layer, p, thick // 2, 255, -1, cv2.LINE_AA)

            col = word_color(i)
            color[layer > 0] = col
            alpha = np.maximum(alpha, layer)

            # Direction chevrons along segments
            arrow_layer = np.zeros((h_img, w_img), np.uint8)
            for s in range(len(pts) - 1):
                self._draw_arrow_chevron(arrow_layer, pts[s], pts[s + 1], 255,
                                         size=max(7, int(cell_px * 0.20)), thickness=2)
            badge_color[arrow_layer > 0] = (255, 255, 255)
            badge_alpha = np.maximum(badge_alpha, arrow_layer)

            # Start (1) and end (len) badges, plus subtle step circles on bends
            dark_col = tuple(max(0, int(ch * 0.55)) for ch in col)
            for step_i, p in enumerate(pts):
                is_start = (step_i == 0)
                is_end = (step_i == len(pts) - 1)
                # Offset badge slightly toward top-left of cell so letter stays visible
                bx = max(badge_r, p[0] - int(cell_px * 0.26))
                by = max(badge_r, p[1] - int(cell_px * 0.26))
                if is_start or is_end:
                    # Filled high-contrast circle with order number
                    c_mask = np.zeros((h_img, w_img), np.uint8)
                    cv2.circle(c_mask, (bx, by), badge_r, 255, -1, cv2.LINE_AA)
                    badge_color[c_mask > 0] = (40, 200, 40) if is_start else dark_col
                    badge_alpha = np.maximum(badge_alpha, c_mask)

                    ring = np.zeros((h_img, w_img), np.uint8)
                    cv2.circle(ring, (bx, by), badge_r, 255, 1, cv2.LINE_AA)
                    txt_str = "1" if is_start else str(len(pts))
                    font_scale = 0.36 if len(txt_str) == 1 else 0.29
                    (tw, th), _ = cv2.getTextSize(txt_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    cv2.putText(ring, txt_str, (bx - tw // 2, by + th // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, 1, cv2.LINE_AA)
                    badge_color[ring > 0] = (255, 255, 255)
                    badge_alpha = np.maximum(badge_alpha, ring)
                else:
                    # Small dot marking intermediate order number on turns
                    dot = np.zeros((h_img, w_img), np.uint8)
                    cv2.circle(dot, (bx, by), max(2, badge_r // 3), 255, -1, cv2.LINE_AA)
                    badge_color[dot > 0] = (255, 255, 255)
                    badge_alpha = np.maximum(badge_alpha, dot)

        # Combine soft line alpha with crisp badge layer (stored premultiplied)
        line_a = (alpha.astype(np.float32) / 255.0) * ALPHA
        badge_a = (badge_alpha.astype(np.float32) / 255.0) * 0.92
        out_a = badge_a + line_a * (1.0 - badge_a)
        out_pm = (badge_color.astype(np.float32) * badge_a[..., None] +
                  color.astype(np.float32) * line_a[..., None] * (1.0 - badge_a[..., None]))

        self.pm = np.clip(out_pm, 0, 255).astype(np.uint8)
        self.alpha = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
        self._mask_key = None
        self._cached_src = None

    def _get_src_with_mask(self, free):
        if free is None or free.all():
            if self._mask_key != "ALL" or getattr(self, "_cached_src", None) is None:
                self._mask_key = "ALL"
                self._cached_src = np.dstack([self.pm, self.alpha])
            return self._cached_src
        mbytes = free.tobytes()
        if mbytes == getattr(self, "_mask_key", None) and getattr(self, "_cached_src", None) is not None:
            return self._cached_src
        w, h = self.size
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
        """Project cached polyline overlay onto `frame` using inverse homography."""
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
        nz = a_u8 > 1
        if not nz.any():
            return
        roi = frame[y0:y1, x0:x1]
        a = a_u8[nz, None].astype(np.float32) * (1.0 / 255.0)
        roi[nz] = np.clip(roi[nz].astype(np.float32) * (1.0 - a) + out[nz, :3].astype(np.float32), 0, 255).astype(np.uint8)
