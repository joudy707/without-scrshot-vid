"""Preprocessing: downscale for detection, clean gray image, binarize."""
import cv2


def downscale(frame, width=480):
    """Small copy for fast grid detection. Returns (small, scale)."""
    scale = width / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, scale


def to_gray(frame, use_clahe=True):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def binarize(gray, method="adaptive", denoise="gaussian"):
    """Returns binary image with INK = 255 (white) on black."""
    if denoise == "gaussian":
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
    elif denoise == "median":
        gray = cv2.medianBlur(gray, 5)
    elif denoise == "bilateral":
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

    if method == "otsu":
        _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        b = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 31, 10,
        )
    return b
