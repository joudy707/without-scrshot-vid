"""P09 diagnostic & before/after benchmark script for B1 profiling and phone-screen stress tests."""
import json
import os
import sys
import time
from collections import Counter
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.overlay import Overlay
from ar_wordsearch.reader import remove_background
from ar_wordsearch.search import search_all
from bonus.arabic.classifier import ArabicLetterReader
from bonus.arabic.segmentation import binarize_arabic_cell, separate_body_and_dots
from bonus.visualization.arabic_status import render_status_bar_unicode
from bonus.visualization.straight_path_overlay import StraightPathOverlay


def run_profile():
    reader = ArabicLetterReader()
    frame = cv2.imread(os.path.join("bonus", "demos", "scene_b1_tilted.png"))
    t0 = time.perf_counter()
    res = detect_grid(frame)
    print(f"detect_grid: {(time.perf_counter() - t0) * 1000:.2f} ms, {res.rows}x{res.cols}")

    cleaned = remove_background(res.warped)
    cells = [cleaned[r * 48:(r + 1) * 48, c * 48:(c + 1) * 48]
             for r in range(res.rows) for c in range(res.cols)]

    t_bin = t_sep = t_cls = 0.0
    for cell in cells:
        a = time.perf_counter()
        ink = binarize_arabic_cell(cell)
        b = time.perf_counter()
        seg = separate_body_and_dots(ink) if ink is not None else None
        c = time.perf_counter()
        if seg is not None:
            reader._score_segmentation(seg)
        d = time.perf_counter()
        t_bin += (b - a) * 1000.0
        t_sep += (c - b) * 1000.0
        t_cls += (d - c) * 1000.0
    print(f"100 cells total: bin={t_bin:.1f}ms  sep={t_sep:.1f}ms  score={t_cls:.1f}ms  sum={t_bin+t_sep+t_cls:.1f}ms")

    words = ["كتاب", "شمس", "قلم", "بحر", "نور", "بيت", "جبل", "صقر", "غائب"]
    found = {w: None for w in words}
    found["نور"] = {"all": [{"cells": [(8, 3), (8, 2), (8, 1)], "doubt": False},
                            {"cells": [(8, 3), (7, 2), (6, 1)], "doubt": False}], "doubt": False}
    ov = Overlay()
    ov.build(found, words, res.rows, res.cols, 0)
    t0 = time.perf_counter()
    for _ in range(30):
        s = frame.copy()
        ov.render(s, res.quad, np.ones((res.rows, res.cols), bool))
    print(f"Core Overlay.render avg: {(time.perf_counter() - t0) * 1000 / 30:.2f} ms")

    sov = StraightPathOverlay()
    sov.build(found, words, res.rows, res.cols, 0)
    t0 = time.perf_counter()
    for _ in range(30):
        s = frame.copy()
        sov.render(s, res.quad, np.ones((res.rows, res.cols), bool))
    print(f"StraightPathOverlay.render avg: {(time.perf_counter() - t0) * 1000 / 30:.2f} ms")

    # Warm status bar cache once, then measure steady-state hit
    render_status_bar_unicode(frame.copy(), words, found, "TRACK", 15.0, extra_hint="g: diag")
    t0 = time.perf_counter()
    for _ in range(30):
        s = frame.copy()
        render_status_bar_unicode(s, words, found, "TRACK", 15.0, extra_hint="g: diag")
    print(f"render_status_bar_unicode (cached) avg: {(time.perf_counter() - t0) * 1000 / 30:.2f} ms")


def run_stress():
    reader = ArabicLetterReader()
    sheet = cv2.imread(os.path.join("bonus", "demos", "puzzle_b1_arabic.png"))
    with open(os.path.join("bonus", "data", "truth_ar.json"), encoding="utf-8") as f:
        truth = json.load(f)
    words = truth["words"]

    def test_cond(name, img):
        r = detect_grid(img)
        if not r.found:
            print(f"  {name:26s}: NO GRID ({r.reason})")
            return
        cw = remove_background(r.warped)
        cands = reader.read_grid(cw, r.cell_px)
        found = search_all(cands, words)
        ok = tot = 0
        bad = []
        for rr in range(r.rows):
            for cc in range(r.cols):
                t3 = cands[rr][cc]
                exp = truth["grid"][rr][cc]
                tot += 1
                if t3 and t3[0][0] == exp:
                    ok += 1
                else:
                    pred = t3[0][0] if t3 else "_"
                    bad.append(f"{exp}->{pred}")
        exp_words = words[:-1]  # all except غائب
        exact_w = sum(1 for w in exp_words if found.get(w) and not found[w]["doubt"])
        doubt_w = sum(1 for w in exp_words if found.get(w) and found[w]["doubt"])
        fp = 1 if found.get(words[-1]) else 0
        top_bad = Counter(bad).most_common(4)
        print(f"  {name:26s}: cells={ok:3d}/{tot} ({100*ok/tot:5.1f}%)  "
              f"words={exact_w}e+{doubt_w}d/8  FP={fp}  errs={top_bad}")

    print("\n--- Phone-screen & webcam degradation stress tests ---")
    H, W = sheet.shape[:2]
    test_cond("clean_sheet", sheet)
    test_cond("low_contrast_0.45", np.clip((sheet.astype(np.float32) - 128) * 0.45 + 150, 0, 255).astype(np.uint8))

    gx = np.linspace(0.55, 1.35, W)[None, :, None]
    glare = np.clip(sheet.astype(np.float32) * gx, 0, 255).astype(np.uint8)
    test_cond("glare_gradient", glare)

    test_cond("blur_sigma_1.6", cv2.GaussianBlur(sheet, (0, 0), 1.6))
    test_cond("blur_sigma_2.2", cv2.GaussianBlur(sheet, (0, 0), 2.2))

    # Smaller phone display (~35% -> ~27 px/cell)
    sm = cv2.resize(sheet, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
    bg = np.full((720, 1280, 3), 100, np.uint8)
    y0, x0 = (720 - sm.shape[0]) // 2, (1280 - sm.shape[1]) // 2
    bg[y0:y0 + sm.shape[0], x0:x0 + sm.shape[1]] = sm
    test_cond("small_phone_35pct", bg)

    # Phone bloom (bright + gamma + blur)
    bloom = np.clip(((cv2.GaussianBlur(sheet, (0, 0), 1.5).astype(np.float32) / 255.0) ** 0.65) * 255, 0, 255).astype(np.uint8)
    test_cond("phone_bloom_gamma_0.65", bloom)

    # Dark phone + JPEG compression
    _, enc = cv2.imencode(".jpg", np.clip(sheet * 0.65 + 40, 0, 255).astype(np.uint8),
                          [cv2.IMWRITE_JPEG_QUALITY, 45])
    test_cond("dark_jpeg_q45", cv2.imdecode(enc, cv2.IMREAD_COLOR))

    # Moire stripes
    mo = np.clip(sheet.astype(np.float32) + (np.sin(np.arange(W) * 0.9)[None, :, None] * 18), 0, 255).astype(np.uint8)
    test_cond("moire_stripes_18", mo)

    # Combined webcam->phone (scale 45% + glare + blur + noise)
    sm2 = cv2.resize(glare, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)
    sm2 = cv2.GaussianBlur(sm2, (0, 0), 0.9)
    rng = np.random.default_rng(1)
    sm2 = np.clip(sm2.astype(np.float32) + rng.normal(0, 5, sm2.shape), 0, 255).astype(np.uint8)
    bg2 = np.full((720, 1280, 3), 90, np.uint8)
    y0, x0 = (720 - sm2.shape[0]) // 2, (1280 - sm2.shape[1]) // 2
    bg2[y0:y0 + sm2.shape[0], x0:x0 + sm2.shape[1]] = sm2
    test_cond("webcam_phone_combo", bg2)

    # Tilted + bloom + downscale + noise (closest to actual phone webcam test!)
    tilt_scene = cv2.imread(os.path.join("bonus", "demos", "scene_b1_tilted.png"))
    wb = np.clip(((cv2.GaussianBlur(tilt_scene, (0, 0), 1.0).astype(np.float32) / 255.0) ** 0.72) * 255, 0, 255).astype(np.uint8)
    test_cond("tilted_phone_bloom", wb)

    # Very soft phone webcam (scale 40% + blur 1.1 + gamma 0.7 + noise 6)
    sm3 = cv2.resize(wb, None, fx=0.80, fy=0.80, interpolation=cv2.INTER_AREA)
    sm3 = np.clip(sm3.astype(np.float32) + rng.normal(0, 4, sm3.shape), 0, 255).astype(np.uint8)
    bg3 = np.full((720, 1280, 3), 85, np.uint8)
    y0, x0 = (720 - sm3.shape[0]) // 2, (1280 - sm3.shape[1]) // 2
    bg3[y0:y0 + sm3.shape[0], x0:x0 + sm3.shape[1]] = sm3
    test_cond("tilted_small_bloom", bg3)

    # Blue/white phone screen white balance shift + slight exposure boost
    wb2 = sheet.astype(np.float32)
    wb2[..., 0] *= 1.12  # cooler blue phone backlight
    wb2[..., 2] *= 0.90
    wb2 = np.clip(wb2 * 1.15 + 15, 0, 255).astype(np.uint8)
    wb2 = cv2.GaussianBlur(wb2, (0, 0), 1.3)
    test_cond("cool_overexposed_blur", wb2)


if __name__ == "__main__":
    run_profile()
    run_stress()
