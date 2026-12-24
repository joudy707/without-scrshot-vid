"""T6 - inverse warping with bilinear interpolation using pixel loops."""
import numpy as np


def _pixel(img, y, x, border):
    h, w = img.shape[:2]
    if 0 <= y < h and 0 <= x < w:
        return img[y, x].astype(np.float64)
    if img.ndim == 3:
        return np.full(img.shape[2], border, dtype=np.float64)
    return float(border)


def _bilinear(img, u, v, border):
    x0, y0 = int(np.floor(u)), int(np.floor(v))
    fx, fy = u - x0, v - y0
    x1, y1 = x0 + 1, y0 + 1
    p00 = _pixel(img, y0, x0, border)
    p10 = _pixel(img, y0, x1, border)
    p01 = _pixel(img, y1, x0, border)
    p11 = _pixel(img, y1, x1, border)
    top = p00 * (1.0 - fx) + p10 * fx
    bot = p01 * (1.0 - fx) + p11 * fx
    return top * (1.0 - fy) + bot * fy


def inverse_warp_bilinear(src, H_dst_to_src, out_size, border_value=0):
    src = np.asarray(src)
    out_w, out_h = out_size
    H = np.asarray(H_dst_to_src, dtype=np.float64)
    shape = (out_h, out_w) + src.shape[2:]
    out = np.zeros(shape, dtype=np.float64)
    for y in range(out_h):
        for x in range(out_w):
            den = H[2, 0] * x + H[2, 1] * y + H[2, 2]
            if abs(den) < 1e-12:
                out[y, x] = border_value
                continue
            u = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / den
            v = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / den
            out[y, x] = _bilinear(src, u, v, border_value)
    if np.issubdtype(src.dtype, np.integer):
        info = np.iinfo(src.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(src.dtype)


def warp_perspective(src, H, dsize, border_value=0):
    return inverse_warp_bilinear(src, np.linalg.inv(np.asarray(H, dtype=np.float64)),
                                 dsize, border_value)
