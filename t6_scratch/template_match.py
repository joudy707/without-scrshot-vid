"""T6 - normalized cross-correlation and template matching using NumPy only."""
import numpy as np


def ncc(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("ncc needs equal shapes")
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    if den < 1e-12:
        return 0.0
    return float((a * b).sum() / den)


def ncc_score_matrix(image, matrix):
    v = np.asarray(image, dtype=np.float32).ravel()
    v = v - v.mean()
    v = v / (np.linalg.norm(v) + 1e-6)
    return matrix @ v


def match_template_ccoeff_normed(image, template):
    img = np.asarray(image, dtype=np.float64)
    tpl = np.asarray(template, dtype=np.float64)
    if img.ndim != 2 or tpl.ndim != 2:
        raise ValueError("grayscale 2D images only")
    h, w = tpl.shape
    if h > img.shape[0] or w > img.shape[1]:
        raise ValueError("template is larger than image")
    t = tpl - tpl.mean()
    t_norm = np.sqrt((t * t).sum())
    windows = np.lib.stride_tricks.sliding_window_view(img, (h, w))
    wc = windows - windows.mean(axis=(2, 3), keepdims=True)
    num = (wc * t).sum(axis=(2, 3))
    den = np.sqrt((wc * wc).sum(axis=(2, 3))) * t_norm
    out = np.zeros(num.shape, dtype=np.float64)
    if t_norm >= 1e-12:
        ok = den >= 1e-12
        out[ok] = num[ok] / den[ok]
    return out.astype(np.float32)
