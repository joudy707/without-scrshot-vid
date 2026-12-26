"""T1 experiments: filters vs noise (PSNR + time), Otsu vs Adaptive, motion blur.
Run: python experiments/t1_filters.py data/photos/snap_xxx.png
Outputs go to results/T1/ (CSV + images) unless out_dir is given."""
import csv
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)


def add_noise(img, sigma=20, seed=0):
    noisy = img.astype(np.float32) + np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def motion_blur(img, k=15, angle=0):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1
    M = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), angle, 1)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    return cv2.filter2D(img, -1, kernel / kernel.sum())


def uneven_light(img):
    h, w = img.shape
    grad = np.tile(np.linspace(0.35, 1.0, w, dtype=np.float32), (h, 1))
    return (img * grad).astype(np.uint8)


FILTERS = {
    "gaussian_5": lambda g: cv2.GaussianBlur(g, (5, 5), 0),
    "median_5": lambda g: cv2.medianBlur(g, 5),
    "bilateral": lambda g: cv2.bilateralFilter(g, 9, 75, 75),
}


def thresholds(g):
    smooth = cv2.GaussianBlur(g, (5, 5), 0)
    _, otsu = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ada = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 10)
    # Keep the same polarity as the reader input: dark strokes on a light background.
    return 255 - otsu, 255 - ada


def read_accuracy(img, truth, reader):
    if truth is None:
        return ""
    if not truth or not truth[0] or any(len(row) != len(truth[0]) for row in truth):
        return ""
    cell_h, cell_w = img.shape[0] // len(truth), img.shape[1] // len(truth[0])
    if cell_h != cell_w or cell_h <= 0:
        return ""
    cell = cell_h
    guesses = reader.read_grid(img, cell)
    total = sum(len(row) for row in truth)
    correct = sum(bool(guesses[r][c]) and guesses[r][c][0][0] == ch
                  for r, row in enumerate(truth) for c, ch in enumerate(row))
    return round(100 * correct / total, 2)


def main(path, truth_path=None, out_dir=None):
    out_dir = out_dir or os.path.join(ROOT, "results", "T1")
    os.makedirs(out_dir, exist_ok=True)
    clean = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if clean is None:
        raise SystemExit(f"Could not read image: {path}")
    truth = ([line.strip().upper() for line in open(truth_path, encoding="utf-8") if line.strip()]
             if truth_path else None)
    reader = None
    if truth:
        from ar_wordsearch.reader import LetterReader
        reader = LetterReader()
    rows = []

    # 1) Filters on reproducible noisy images
    for sigma in (10, 20, 40):
        noisy = add_noise(clean, sigma, seed=sigma)
        rows.append(["noise", sigma, "none", round(cv2.PSNR(clean, noisy), 3), 0.0,
                     read_accuracy(noisy, truth, reader)])
        for name, f in FILTERS.items():
            t0 = time.perf_counter()
            for _ in range(10):
                out = f(noisy)
            ms = (time.perf_counter() - t0) * 100  # avg ms over 10 runs
            rows.append(["noise", sigma, name, round(cv2.PSNR(clean, out), 3), round(ms, 3),
                         read_accuracy(out, truth, reader)])
            cv2.imwrite(os.path.join(out_dir, f"noise{sigma}_{name}.png"), out)

    # 2) Synthetic motion blur, followed by each denoising filter
    for k in (5, 15, 25):
        blurred = motion_blur(clean, k)
        rows.append(["motion_blur", k, "none", round(cv2.PSNR(clean, blurred), 3), 0.0,
                     read_accuracy(blurred, truth, reader)])
        cv2.imwrite(os.path.join(out_dir, f"blur_k{k}.png"), blurred)
        for name, f in FILTERS.items():
            t0 = time.perf_counter()
            out = f(blurred)
            ms = (time.perf_counter() - t0) * 1000
            rows.append(["motion_blur", k, name, round(cv2.PSNR(clean, out), 3), round(ms, 3),
                         read_accuracy(out, truth, reader)])
            cv2.imwrite(os.path.join(out_dir, f"blur{k}_{name}.png"), out)

    # 3) Otsu vs Adaptive on uneven lighting, evaluated by reading accuracy.
    uneven = uneven_light(clean)
    for name, b in zip(("otsu", "adaptive"), thresholds(uneven)):
        cv2.imwrite(os.path.join(out_dir, f"uneven_{name}.png"), b)
        start = time.perf_counter()
        for _ in range(10):
            result = thresholds(uneven)[0 if name == "otsu" else 1]
        ms = (time.perf_counter() - start) * 100
        rows.append(["uneven_light", "gradient_0.35_to_1.0", name, "", round(ms, 3),
                     read_accuracy(b, truth, reader)])

    with open(os.path.join(out_dir, "t1_filters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "level", "method", "psnr_db", "time_ms", "letter_accuracy_percent"])
        w.writerows(rows)
    print("Saved", os.path.join(out_dir, "t1_filters.csv"), "and images")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: python experiments/t1_filters.py image.jpg [truth.txt]")
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
