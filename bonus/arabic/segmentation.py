"""Bonus B1: Dot-preserving, phone-screen-robust Arabic cell segmentation & body/dot separation.

Classical Computer Vision only:
- Histogram contrast check (protects thin 'ا' occupying < 2% of cell pixels)
- Mild unsharp mask + Otsu binarization for main body extraction
- Dual-threshold local-background dot recovery (recovers faint dots washed out by phone
  screen bloom, glare, or webcam defocus blur!)
- Grayscale local-minima peak counting inside merged dot components (distinguishes
  merged 2-dot bars like ت/ق/ي and 3-dot clusters like ث/ش!)
- Column-local above/below ink test (distinguishes ظ beside tall stem from ج/ك under roof)
- Vectorized LUT mask extraction for real-time speed
"""
from dataclasses import dataclass, field
import cv2
import numpy as np

SIZE = 32


@dataclass
class CellSegmentation:
    body_mask: np.ndarray           # binary (H, W) uint8 (0/255) - main glyph body only
    full_mask: np.ndarray           # binary (H, W) uint8 (0/255) - body + kept dots/marks
    dot_mask: np.ndarray            # binary (H, W) uint8 (0/255) - separated dot components only
    dot_count: int = 0              # estimated total dot count (accounting for merged dots)
    raw_dot_components: int = 0     # raw connected-component count classified as dots
    dot_pos: str = "none"           # "none" | "above" | "below" | "inside" | "mixed"
    merged_dots: bool = False       # True if any dot component looks like a merged 2/3-dot cluster
    body_bbox: tuple = (0, 0, 0, 0) # (x, y, w, h)
    body_aspect: float = 1.0        # w / h of main body
    body_holes: int = 0
    dot_area_ratio: float = 0.0     # total dot area / main body area
    dot_rel_y: float = 0.5          # weighted dot centroid y normalized to body height
    dot_boxes: list = field(default_factory=list)  # [(x, y, w, h, est_count, pos), ...]
    recovered_faint_dots: int = 0   # count of dots recovered via secondary soft threshold
    gray_roi: np.ndarray = None     # upscaled grayscale ROI (used for peak counting & diagnostics)


def _pcts(img, qs):
    """Fast uint8 histogram percentiles (avoids sorting)."""
    cum = np.cumsum(np.bincount(img.ravel(), minlength=256))
    out = []
    n = img.size - 1
    for q in qs:
        pos = n * q / 100.0
        lo = int(pos)
        a = int(np.searchsorted(cum, lo, side="right"))
        b = int(np.searchsorted(cum, min(lo + 1, n), side="right"))
        out.append(a + (b - a) * (pos - lo))
    return out


def normalize_binary(mask, size=SIZE, pad=3):
    """Crop tightly around ink, preserve aspect ratio, center on (size, size) canvas."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((size, size), np.uint8)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    target = max(4, size - 2 * pad)
    s = target / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return cv2.GaussianBlur(out, (3, 3), 0)


def count_holes(mask):
    b = cv2.copyMakeBorder((mask > 100).astype(np.uint8) * 255, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    _, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return 0 if hier is None else int(sum(h[3] >= 0 for h in hier[0]))


def binarize_arabic_cell(cell, target_min_dim=88, return_gray=False):
    """Upscale and binarize an Arabic cell WITHOUT eroding small dots.

    Returns binary ink image (255 = ink) or None if blank/too small.
    When `return_gray=True`, returns `(ink, roi_smooth)`.
    """
    if cell is None or cell.ndim < 2 or cell.shape[0] < 12 or cell.shape[1] < 12:
        return (None, None) if return_gray else None
    if cell.ndim == 3:
        cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    # Gentle crop margin so outer dots of ش/ث/ق/ب are never sliced off
    m = max(1, min(cell.shape[0], cell.shape[1]) // 16)
    crop = cell[m:-m, m:-m]
    if crop.size == 0:
        return (None, None) if return_gray else None

    scale = max(1.4, target_min_dim / float(min(crop.shape[0], crop.shape[1])))
    scale = min(scale, 3.2)
    roi = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    roi = cv2.GaussianBlur(roi, (3, 3), 0)
    _, p2, p98 = _pcts(roi, (0.5, 2, 98))
    # Thin glyphs like isolated 'ا' (alef) occupy < 2% of the cell, so check min too
    roi_min = float(roi.min())
    low_spread = (p98 - p2 < 24)
    if low_spread and (p98 - roi_min < 45):
        return (None, None) if return_gray else None

    # Mild unsharp mask sharpens strokes and faint dots
    sharp = cv2.addWeighted(roi, 2.2, cv2.GaussianBlur(roi, (0, 0), 3.5), -1.2, 0)
    otsu_t, _ = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_s = float(sharp.min()) if low_spread else _pcts(sharp, (2,))[0]
    thr = dark_s + 0.88 * (otsu_t - dark_s)
    _, ink = cv2.threshold(sharp, thr, 255, cv2.THRESH_BINARY_INV)
    if return_gray:
        return ink, roi
    return ink


def _count_dark_peaks(gray_roi, comp_mask, x, y, w, h, body_min_val):
    """Count distinct local darkness minima inside a single connected dot component.

    Helps split blurred/touching 2-dot bars (ت/ق/ي) and 3-dot clusters (ث/ش) without
    relying solely on bounding-box area ratios.
    """
    if gray_roi is None or w < 6 or h < 4:
        return 0
    sub_g = gray_roi[y:y + h, x:x + w]
    sub_m = comp_mask[y:y + h, x:x + w]
    # Smooth slightly to avoid pixel-noise false minima
    sm = cv2.GaussianBlur(sub_g, (3, 3), 0.7)
    ksize = max(3, (min(w, h) // 3) | 1)
    ksize = min(ksize, 7)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    er = cv2.erode(sm, ker)
    # Local minima strictly inside the dot mask and meaningfully darker than background
    bg_est = float(np.percentile(gray_roi, 92))
    dark_cut = bg_est - max(18.0, 0.25 * (bg_est - body_min_val))
    minima = (sm <= er) & (sub_m > 0) & (sm.astype(np.float32) <= dark_cut)
    n_p, _, st_p, _ = cv2.connectedComponentsWithStats(minima.astype(np.uint8), connectivity=8)
    # Count distinct minima (exclude background 0)
    return min(max(0, n_p - 1), 3)


def _recover_faint_dots(ink, gray_roi, main_mask, body_bbox):
    """Secondary soft-threshold pass to recover faint dots washed out by phone bloom or blur.

    Only searches outside a slightly dilated main body mask so body strokes are untouched,
    and requires both genuine local-background darkness AND compact dot-like geometry.
    """
    if gray_roi is None:
        return ink, 0
    H, W = ink.shape
    bx0, by0, bw, bh = body_bbox
    bg = cv2.GaussianBlur(gray_roi, (0, 0), max(5.0, min(H, W) * 0.14))
    diff = bg.astype(np.float32) - gray_roi.astype(np.float32)
    # Estimate true ink contrast from the main body itself
    body_vals = gray_roi[main_mask > 0]
    if body_vals.size < 10:
        return ink, 0
    p95_bg = float(np.percentile(gray_roi, 95))
    body_dark = float(np.percentile(body_vals, 15))
    contrast = max(1.0, p95_bg - body_dark)
    # Soft threshold sits cleanly in the measured SNR gap between dotless noise (<=0.15*c)
    # and faint blurred dots (>=0.19*c).
    soft_thr = max(12.0, 0.15 * contrast)
    soft_bin = (diff >= soft_thr).astype(np.uint8) * 255

    # Exclude the body region and already-detected strong ink components
    exclude = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    candidates = cv2.bitwise_and(soft_bin, cv2.bitwise_not(exclude))
    if not candidates.any():
        return ink, 0

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    if n <= 1:
        return ink, 0
    cell_area = float(H * W)
    b_area = float((main_mask > 0).sum())
    # Real faint single dots at 88x88 are typically 5-16 px; old 0.0022 (17 px) discarded them!
    min_dot = max(4.0, 0.0006 * cell_area)
    max_dot = max(40.0, 0.24 * b_area)
    # Search window around the main body (dots sit above/below/inside the body)
    sx0 = max(0, bx0 - int(0.28 * bw))
    sx1 = min(W, bx0 + bw + int(0.28 * bw))
    sy0 = max(0, by0 - int(0.75 * bh))
    sy1 = min(H, by0 + bh + int(0.70 * bh))

    lut = np.zeros(n, np.uint8)
    recovered = 0
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        if area < min_dot or area > max_dot:
            continue
        if not (sx0 <= cx <= sx1 and sy0 <= cy <= sy1):
            continue
        # Reject outer border slivers
        if cx < 0.08 * W or cx > 0.92 * W or cy < 0.07 * H or cy > 0.93 * H:
            continue
        # Real Arabic dots are compact circles/squares or wide horizontal pairs — NEVER
        # tall narrow vertical slivers caused by blur/bleed along vertical stems (ر, ل, ا).
        if h > 1.60 * w:
            continue
        aspect = w / float(max(1, h))
        if aspect > 3.6:
            continue
        # Peak darkness strictly above dotless sensor-noise floor (<=0.15*contrast)
        peak_diff = float(diff[labels == i].max())
        if peak_diff < max(16.0, 0.175 * contrast):
            continue
        # Check solidity (compact dot or bar, not a wispy ring/artifact)
        solidity = area / float(max(1, w * h))
        if solidity < 0.30:
            continue
        lut[i] = 255
        recovered += 1

    if recovered == 0:
        return ink, 0
    return cv2.bitwise_or(ink, lut[labels]), recovered


def separate_body_and_dots(ink, gray_roi=None, recover_faint=True):
    """Separate main letter body from Arabic dot components using Connected Components.

    Handles:
    - Thin grid frame lines near OUTER cell edges (never drops centered tall 'ا')
    - Faint/blurred dots washed out by bright phone screens (secondary soft pass)
    - Single dots, merged 2-dot bars, and merged 3-dot clusters (geometry + local minima)
    - Relative dot position: above / below / inside / mixed (column-local ink check)
    """
    H, W = ink.shape
    cell_area = float(H * W)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return None

    # Low enough to keep both 3x3 blurred Arabic dots (e.g. 'ي' at 88x88 ~ 7-9 px each)
    min_speck = max(4.0, 0.0007 * cell_area)
    valid = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        if area < min_speck:
            continue
        is_horiz_line = (w > 0.88 * W and h < 0.14 * H) and (cy < 0.16 * H or cy > 0.84 * H)
        is_vert_line = (h > 0.88 * H and w < 0.14 * W) and (cx < 0.16 * W or cx > 0.84 * W)
        if is_horiz_line or is_vert_line:
            continue
        near_edge = (cx < 0.06 * W or cx > 0.94 * W or cy < 0.06 * H or cy > 0.94 * H)
        if near_edge and area < 0.015 * cell_area:
            continue
        valid.append(i)

    if not valid:
        return None

    def body_priority(idx):
        cx, cy = centroids[idx]
        dist_center = np.hypot((cx - W / 2) / W, (cy - H / 2) / H)
        area = float(stats[idx, cv2.CC_STAT_AREA])
        return area * (1.0 - 0.35 * min(1.0, dist_center))

    main_idx = max(valid, key=body_priority)
    main_mask_0 = (labels == main_idx).astype(np.uint8) * 255
    mx0, my0, mw0, mh0 = (int(v) for v in stats[main_idx][:4])

    # Optional secondary pass to recover faint dots washed out by phone bloom/blur
    recovered = 0
    if recover_faint and gray_roi is not None:
        ink2, recovered = _recover_faint_dots(ink, gray_roi, main_mask_0, (mx0, my0, mw0, mh0))
        if recovered > 0:
            ink = ink2
            n, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
            valid = []
            for i in range(1, n):
                x, y, w, h, area = (int(v) for v in stats[i])
                cx, cy = float(centroids[i][0]), float(centroids[i][1])
                if area < min_speck:
                    continue
                is_horiz_line = (w > 0.88 * W and h < 0.14 * H) and (cy < 0.16 * H or cy > 0.84 * H)
                is_vert_line = (h > 0.88 * H and w < 0.14 * W) and (cx < 0.16 * W or cx > 0.84 * W)
                if is_horiz_line or is_vert_line:
                    continue
                near_edge = (cx < 0.06 * W or cx > 0.94 * W or cy < 0.06 * H or cy > 0.94 * H)
                if near_edge and area < 0.015 * cell_area:
                    continue
                valid.append(i)
            main_idx = max(valid, key=body_priority)

    main_area = float(stats[main_idx, cv2.CC_STAT_AREA])
    mx, my, mw, mh = (int(v) for v in stats[main_idx][:4])

    body_ids = [main_idx]
    dot_ids = []

    for i in valid:
        if i == main_idx:
            continue
        x, y, w, h, area = (int(v) for v in stats[i])
        area_ratio = area / main_area
        dx_span = max(mx - (x + w), x - (mx + mw), 0)
        dy_span = max(my - (y + h), y - (my + mh), 0)
        if dx_span > 0.55 * max(mw, mh) or dy_span > 0.78 * max(mw, mh):
            continue
        if area_ratio >= 0.45 and max(w, h) > 0.45 * max(mw, mh):
            body_ids.append(i)
            continue
        if area_ratio <= 0.44 and max(w, h) <= 0.65 * max(mw, mh):
            dot_ids.append(i)

    # Vectorized LUT mask extraction (faster than looping labels == i)
    body_lut = np.zeros(n, np.uint8)
    for i in body_ids:
        body_lut[i] = 255
    body_mask = body_lut[labels]

    bys, bxs = np.nonzero(body_mask)
    if len(bys) == 0:
        return None
    bx0, bx1 = int(bxs.min()), int(bxs.max()) + 1
    by0, by1 = int(bys.min()), int(bys.max()) + 1
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    b_area = float(bys.size)
    b_aspect = bw / float(bh)
    b_holes = count_holes(body_mask)

    body_min_val = float(gray_roi[body_mask > 0].min()) if gray_roi is not None else 30.0

    dot_lut = np.zeros(n, np.uint8)
    dot_boxes = []
    merged_dots = False

    dot_areas = sorted(float(stats[i, cv2.CC_STAT_AREA]) for i in dot_ids)
    ref_area = dot_areas[0] if dot_areas else 0.0
    if ref_area > 0.16 * b_area:
        ref_area = 0.08 * b_area

    total_dot_count = 0
    total_dot_area = 0.0
    weighted_y_sum = 0.0
    pos_votes = {"above": 0, "below": 0, "inside": 0}

    for i in dot_ids:
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        aspect = w / float(max(1, h))
        ratio_to_ref = area / max(ref_area, 1.0)
        ratio_to_body = area / max(b_area, 1.0)

        # Estimate dot count from geometry + (if available) grayscale local minima peaks
        est_count = 1
        if len(dot_ids) == 1:
            if (aspect >= 1.60 and ratio_to_body >= 0.08) or ratio_to_body >= 0.165:
                if ratio_to_body >= 0.23 or (w >= 0.40 * bw and h >= 0.28 * bh and aspect < 1.65):
                    est_count = 3
                else:
                    est_count = 2
                merged_dots = True
            elif aspect >= 1.85 and w >= 0.18 * bw and ratio_to_body >= 0.025:
                # Thin horizontally elongated bar (e.g. merged 2 dots of ق/ت/ي on a thick body)
                est_count = 2
                merged_dots = True
            elif gray_roi is not None and ratio_to_body >= 0.055 and (w >= 0.22 * bw or h >= 0.20 * bh):
                comp_m = (labels == i).astype(np.uint8)
                peaks = _count_dark_peaks(gray_roi, comp_m, x, y, w, h, body_min_val)
                if peaks >= 2:
                    est_count = peaks
                    merged_dots = True
        else:
            if ratio_to_ref >= 2.45 and ratio_to_body >= 0.16:
                est_count = 3
                merged_dots = True
            elif (ratio_to_ref >= 1.65 and aspect >= 1.45) or ratio_to_ref >= 1.95:
                est_count = 2
                merged_dots = True

        # Column-local above/below ink test: separates ظ (no ink above dot -> above)
        # from ج/ك (body roof/stroke above dot -> inside/below).
        rel_y = (cy - by0) / float(bh)
        rel_x = (cx - bx0) / float(bw)
        in_x = 0.10 <= rel_x <= 0.90
        col_x0 = max(0, x)
        col_x1 = min(W, x + w)
        has_body_above = bool(y > 0 and (body_mask[:y, col_x0:col_x1] > 0).any())
        has_body_below = bool(y + h < H and (body_mask[y + h:, col_x0:col_x1] > 0).any())
        if cy < by0 + 0.20 * bh:
            pos = "above"
        elif cy > by1 - 0.16 * bh:
            pos = "below"
        elif not has_body_above and has_body_below:
            pos = "above"
        elif has_body_above and not has_body_below:
            pos = "below"
        elif in_x and 0.20 <= rel_y <= 0.85:
            pos = "inside"
        elif rel_y < 0.50:
            pos = "above"
        else:
            pos = "below"

        pos_votes[pos] += est_count
        total_dot_count += est_count
        total_dot_area += area
        weighted_y_sum += cy * area
        dot_lut[i] = 255
        dot_boxes.append((x, y, w, h, est_count, pos))

    dot_mask = dot_lut[labels]

    if total_dot_count == 0:
        dot_pos = "none"
        dot_rel_y = 0.5
    else:
        dot_rel_y = (weighted_y_sum / max(total_dot_area, 1.0) - by0) / float(bh)
        nonzero = [k for k, v in pos_votes.items() if v > 0]
        if len(nonzero) == 1:
            dot_pos = nonzero[0]
        elif pos_votes["above"] > 0 and pos_votes["below"] > 0:
            dot_pos = "mixed"
        else:
            dot_pos = max(pos_votes, key=pos_votes.get)

    full_mask = cv2.bitwise_or(body_mask, dot_mask)
    return CellSegmentation(
        body_mask=body_mask,
        full_mask=full_mask,
        dot_mask=dot_mask,
        dot_count=min(total_dot_count, 4),
        raw_dot_components=len(dot_ids),
        dot_pos=dot_pos,
        merged_dots=merged_dots,
        body_bbox=(bx0, by0, bw, bh),
        body_aspect=float(b_aspect),
        body_holes=b_holes,
        dot_area_ratio=float(total_dot_area / max(b_area, 1.0)),
        dot_rel_y=float(dot_rel_y),
        dot_boxes=dot_boxes,
        recovered_faint_dots=recovered,
        gray_roi=gray_roi,
    )


def extract_body_and_dots(cell, target_min_dim=88, recover_faint=True):
    """Full cell -> binarization -> dot recovery -> connected-components body/dot separation."""
    ink, roi = binarize_arabic_cell(cell, target_min_dim=target_min_dim, return_gray=True)
    if ink is None:
        return None
    return separate_body_and_dots(ink, gray_roi=roi, recover_faint=recover_faint)
