"""Bonus B1: Dot-preserving Arabic cell segmentation & body/dot separation.

Uses Classical Computer Vision only:
- Histogram contrast check & unsharp-enhanced Otsu binarization
- Connected Components (8-connectivity) WITHOUT dot-erasing morphological opening
- Main letter-body extraction vs. dot-component extraction
- Dot count estimation (including merged 2-dot bars & 3-dot clusters)
- Dot position estimation relative to the main body (above / below / inside)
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


def _pcts(img, qs):
    """Fast uint8 histogram percentiles (avoids sorting)."""
    cum = np.cumsum(np.bincount(img.ravel(), minlength=256))
    out = []
    for q in qs:
        pos = (img.size - 1) * q / 100.0
        lo = int(pos)
        a = np.searchsorted(cum, lo, side="right")
        b = np.searchsorted(cum, min(lo + 1, img.size - 1), side="right")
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


def binarize_arabic_cell(cell, target_min_dim=112):
    """Upscale and binarize an Arabic cell WITHOUT eroding small dots.

    Returns binary ink image (255 = ink) or None if the cell is blank/too small.
    """
    if cell is None or cell.ndim < 2 or cell.shape[0] < 12 or cell.shape[1] < 12:
        return None
    if cell.ndim == 3:
        cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    # Gentle crop margin (smaller than English //12 so outer dots are never sliced off)
    m = max(1, min(cell.shape[0], cell.shape[1]) // 16)
    crop = cell[m:-m, m:-m]
    if crop.size == 0:
        return None

    scale = max(1.5, target_min_dim / float(min(crop.shape[0], crop.shape[1])))
    scale = min(scale, 4.0)
    roi = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    roi = cv2.GaussianBlur(roi, (3, 3), 0)
    p05, p2, p98 = _pcts(roi, (0.5, 2, 98))
    # Thin glyphs like isolated 'ا' (alef) occupy < 2% of the cell, so check p0.5/min too!
    if (p98 - p2 < 24) and (p98 - float(roi.min()) < 45):
        return None
    if p98 - p2 < 24:
        dark = float(roi.min())
    else:
        dark = p2

    # Mild unsharp mask enhances faint dots without amplifying paper texture excessively
    sharp = cv2.addWeighted(roi, 2.2, cv2.GaussianBlur(roi, (0, 0), 4.0), -1.2, 0)
    otsu_t, _ = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_s = float(sharp.min()) if (p98 - p2 < 24) else _pcts(sharp, (2,))[0]
    # Slightly higher threshold weight (0.88) keeps thin/small dots intact
    thr = dark_s + 0.88 * (otsu_t - dark_s)
    _, ink = cv2.threshold(sharp, thr, 255, cv2.THRESH_BINARY_INV)
    return ink


def separate_body_and_dots(ink):
    """Separate main letter body from Arabic dot components using Connected Components.

    Handles:
    - Thin grid frame lines near cell edges (rejected without morphological erosion)
    - Tiny noise specks (< 0.12% cell area)
    - Single dots, merged 2-dot bars, and merged 3-dot triangular clusters
    - Relative dot position: above / below / inside / mixed
    """
    H, W = ink.shape
    cell_area = float(H * W)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return None

    # Filter obvious grid lines and microscopic speckle noise
    min_speck = max(6.0, 0.0012 * cell_area)
    valid = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        if area < min_speck:
            continue
        # Reject long thin border/grid lines hugging the OUTER cell edges.
        # NEVER reject a tall thin 'ا' (alef) centered horizontally inside the cell!
        is_horiz_line = (w > 0.88 * W and h < 0.14 * H) and (cy < 0.16 * H or cy > 0.84 * H)
        is_vert_line = (h > 0.88 * H and w < 0.14 * W) and (cx < 0.16 * W or cx > 0.84 * W)
        if is_horiz_line or is_vert_line:
            continue
        # Reject edge slivers hugging the outer boundary completely
        near_edge = (cx < 0.06 * W or cx > 0.94 * W or cy < 0.06 * H or cy > 0.94 * H)
        if near_edge and area < 0.015 * cell_area:
            continue
        valid.append(i)

    if not valid:
        return None

    # Prefer central large component as the main body
    def body_priority(idx):
        cx, cy = centroids[idx]
        dist_center = np.hypot((cx - W / 2) / W, (cy - H / 2) / H)
        area = stats[idx, cv2.CC_STAT_AREA]
        # Strong penalty only for tiny blobs far from center
        return area * (1.0 - 0.35 * min(1.0, dist_center))

    main_idx = max(valid, key=body_priority)
    main_area = float(stats[main_idx, cv2.CC_STAT_AREA])
    mx, my, mw, mh = (int(v) for v in stats[main_idx][:4])
    main_cx, main_cy = float(centroids[main_idx][0]), float(centroids[main_idx][1])

    body_ids = [main_idx]
    dot_ids = []

    for i in valid:
        if i == main_idx:
            continue
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        area_ratio = area / main_area
        # Horizontal distance from body span (dots sit near or above/below the body)
        dx_span = max(mx - (x + w), x - (mx + mw), 0)
        dy_span = max(my - (y + h), y - (my + mh), 0)
        if dx_span > 0.55 * max(mw, mh) or dy_span > 0.75 * max(mw, mh):
            continue

        # Large companion stroke (>= 45% of main body) is part of the body, not a dot
        if area_ratio >= 0.45 and max(w, h) > 0.45 * max(mw, mh):
            body_ids.append(i)
            continue

        # Compact or merged-dot candidate
        if area_ratio <= 0.44 and max(w, h) <= 0.65 * max(mw, mh):
            dot_ids.append(i)

    body_mask = np.zeros((H, W), np.uint8)
    for i in body_ids:
        body_mask[labels == i] = 255

    # Recompute unified body bounding box
    bys, bxs = np.nonzero(body_mask)
    if len(bys) == 0:
        return None
    bx0, bx1 = int(bxs.min()), int(bxs.max()) + 1
    by0, by1 = int(bys.min()), int(bys.max()) + 1
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    b_area = float((body_mask > 0).sum())
    b_aspect = bw / float(bh)
    b_holes = count_holes(body_mask)

    dot_mask = np.zeros((H, W), np.uint8)
    dot_boxes = []
    merged_dots = False

    # Estimate single-dot reference area from the smallest plausible dot component
    dot_areas = sorted(float(stats[i, cv2.CC_STAT_AREA]) for i in dot_ids)
    # Typical single dot in Arabic fonts has area ~ 0.03-0.14 of body area
    ref_area = dot_areas[0] if dot_areas else 0.0
    if ref_area > 0.16 * b_area:
        # All components are large -> probably merged 2- or 3-dot blob!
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

        # Estimate how many dots this single connected component contains
        # (handles blur/low-res merging of 2 dots into a bar or 3 into a triangle!)
        est_count = 1
        if len(dot_ids) == 1:
            if (aspect >= 1.60 and ratio_to_body >= 0.08) or ratio_to_body >= 0.165:
                if ratio_to_body >= 0.23 or (w >= 0.40 * bw and h >= 0.28 * bh and aspect < 1.65):
                    est_count = 3
                else:
                    est_count = 2
                merged_dots = True
        else:
            # Multiple components: compare each blob to the smallest dot blob
            if ratio_to_ref >= 2.45 and ratio_to_body >= 0.16:
                est_count = 3
                merged_dots = True
            elif (ratio_to_ref >= 1.65 and aspect >= 1.45) or ratio_to_ref >= 1.95:
                est_count = 2
                merged_dots = True

        # Classify position relative to the main body geometry
        # Use column-local body ink above/below the dot to distinguish ظ (dot beside tall stem,
        # NO ink above it -> "above") from ج/ك (dot UNDER a roof/stroke -> "inside"/"below").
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
            # Sits above the local body contour (e.g. ظ beside its tall ascender!)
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
        dot_mask[labels == i] = 255
        dot_boxes.append((x, y, w, h, est_count, pos))

    # Resolve overall dot_pos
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
    )


def extract_body_and_dots(cell, target_min_dim=112):
    """Full cell -> binarization -> connected-components body/dot separation."""
    ink = binarize_arabic_cell(cell, target_min_dim=target_min_dim)
    if ink is None:
        return None
    return separate_body_and_dots(ink)
