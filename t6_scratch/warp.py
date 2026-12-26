"""T6 - inverse warping with bilinear interpolation (NumPy vectorized, no pixel loops).

Design notes
------------
Matches cv2.warpPerspective(INTER_LINEAR, BORDER_CONSTANT) pixel-for-pixel.

OpenCV's bilinear implementation does NOT set a whole destination pixel to
border_value just because the sample point is slightly outside the image.
Instead it blends normally, treating any out-of-image neighbour as border_value.
This is equivalent to padding the source image by 1 pixel of border_value on
every side and then doing unclamped bilinear — which is what we do here.

Steps
-----
1. Build a vectorized grid of destination pixel coordinates.
2. Project each pixel to floating-point source coordinates (u, v) via H_inv.
3. Mark pixels whose projective denominator is degenerate (pure border_value).
4. Pad source by 1 pixel of border_value on each side.
5. Shift (u, v) by +1 into padded coordinates; compute integer floors and
   fractional weights — no loop over pixels.
6. Gather four neighbours with fancy indexing; bilinear blend.
7. Write border_value only into the degenerate pixels.
"""
import numpy as np


def inverse_warp_bilinear(src, H_dst_to_src, out_size, border_value=0):
    src = np.asarray(src)
    H = np.asarray(H_dst_to_src, dtype=np.float64)
    out_w, out_h = out_size
    h_src, w_src = src.shape[:2]
    is_color = src.ndim == 3

    # ------------------------------------------------------------------ step 1
    xs = np.arange(out_w, dtype=np.float64)
    ys = np.arange(out_h, dtype=np.float64)
    xg, yg = np.meshgrid(xs, ys)                       # (out_h, out_w)

    # ------------------------------------------------------------------ step 2
    den = H[2, 0] * xg + H[2, 1] * yg + H[2, 2]
    degenerate = np.abs(den) < 1e-12
    den_safe = np.where(degenerate, 1.0, den)

    u = (H[0, 0] * xg + H[0, 1] * yg + H[0, 2]) / den_safe
    v = (H[1, 0] * xg + H[1, 1] * yg + H[1, 2]) / den_safe

    # ------------------------------------------------------------------ step 4
    # Pad source by exactly 1 pixel of border_value on all sides.
    # After padding, src[r, c] lives at padded[r+1, c+1].
    # A sample at u in [0, w_src-1] maps to up = u+1 in [1, w_src],
    # so both floor(up) and floor(up)+1 are within [0, w_src+1] = padded width.
    # Samples outside [-1, w_src] / [-1, h_src] are clamped; the extra 1-pixel
    # border ensures the blend weights reach zero before we ever clamp — which
    # exactly reproduces OpenCV's BORDER_CONSTANT bilinear behaviour.
    bv = float(border_value)
    if is_color:
        pad_width = ((1, 1), (1, 1), (0, 0))
    else:
        pad_width = ((1, 1), (1, 1))
    padded = np.pad(src.astype(np.float64), pad_width,
                    mode='constant', constant_values=bv)
    ph, pw = padded.shape[:2]

    # ------------------------------------------------------------------ step 5
    up = u + 1.0    # shifted source x in padded space
    vp = v + 1.0    # shifted source y in padded space

    x0 = np.floor(up).astype(np.int64)
    y0 = np.floor(vp).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    fx = up - x0    # in [0, 1)
    fy = vp - y0

    # Clamp to valid padded range so fancy indexing never goes out of bounds
    x0 = np.clip(x0, 0, pw - 1)
    x1 = np.clip(x1, 0, pw - 1)
    y0 = np.clip(y0, 0, ph - 1)
    y1 = np.clip(y1, 0, ph - 1)

    # ------------------------------------------------------------------ step 6
    # Gather four neighbours with fancy indexing — zero pixel loops
    p00 = padded[y0, x0]   # (out_h, out_w [, C])
    p10 = padded[y0, x1]
    p01 = padded[y1, x0]
    p11 = padded[y1, x1]

    if is_color:
        fx = fx[..., np.newaxis]
        fy = fy[..., np.newaxis]

    top = p00 * (1.0 - fx) + p10 * fx
    bot = p01 * (1.0 - fx) + p11 * fx
    out = top * (1.0 - fy) + bot * fy

    # ------------------------------------------------------------------ step 7
    # Only truly degenerate pixels (den ≈ 0) become border_value wholesale
    out[degenerate] = bv

    # Cast back to source dtype
    if np.issubdtype(src.dtype, np.integer):
        info = np.iinfo(src.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(src.dtype)


def warp_perspective(src, H, dsize, border_value=0):
    """Drop-in wrapper: forward homography H (src->dst) is inverted internally."""
    return inverse_warp_bilinear(
        src,
        np.linalg.inv(np.asarray(H, dtype=np.float64)),
        dsize,
        border_value,
    )
