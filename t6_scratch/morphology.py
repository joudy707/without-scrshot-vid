"""T6 - morphology from scratch using NumPy only."""
import numpy as np


def _apply(img, kernel, mode):
    img = np.asarray(img)
    kernel = np.asarray(kernel).astype(bool)
    if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel must be 2D with odd size")
    h, w = img.shape[:2]
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2
    if mode == "erode":
        if img.dtype == bool:
            border = True
        elif np.issubdtype(img.dtype, np.integer):
            border = np.iinfo(img.dtype).max
        else:
            border = np.inf
    else:
        if img.dtype == bool:
            border = False
        elif np.issubdtype(img.dtype, np.integer):
            border = 0
        else:
            border = -np.inf
    padded = np.pad(img, ((py, py), (px, px)), constant_values=border)
    out = None
    for dy in range(kh):
        for dx in range(kw):
            if not kernel[dy, dx]:
                continue
            part = padded[dy:dy + h, dx:dx + w]
            if out is None:
                out = part.copy()
            elif mode == "erode":
                np.minimum(out, part, out=out)
            else:
                np.maximum(out, part, out=out)
    return out


def erode(img, kernel):
    return _apply(img, kernel, "erode")


def dilate(img, kernel):
    return _apply(img, kernel, "dilate")


def opening(img, kernel):
    return dilate(erode(img, kernel), kernel)


def closing(img, kernel):
    return erode(dilate(img, kernel), kernel)
