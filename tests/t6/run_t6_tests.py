"""T6 tests: compare the NumPy-only T6 modules against OpenCV on project data.

Run from the project root:
    .venv\\Scripts\\python.exe tests\\t6\\run_t6_tests.py

Results are written to results/t6/:
    t6_results.json, t6_results.csv, t6_report.md
Exit code is 0 when no test failed (warnings are allowed), 1 otherwise.
"""
from __future__ import annotations

import ast
import csv
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parents[1]
T6_DIR = ROOT / "t6_scratch"
RESULTS_DIR = ROOT / "results" / "t6"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LetterReader
from t6_scratch import components as tcomp
from t6_scratch import homography as thom
from t6_scratch import morphology as tmorph
from t6_scratch import template_match as tmatch
from t6_scratch import warp as twarp
from t6_scratch.reader import T6LetterReader

T6_MODULE_FILES = ["homography.py", "warp.py", "morphology.py", "components.py", "template_match.py"]
FORBIDDEN_LIBS = {"cv2", "skimage", "scipy", "sklearn", "tensorflow", "torch", "PIL"}
SNAPSHOT_CASES = [
    ("snap_1798052388680.png", "8x8"),
    ("snap_1798050037411.png", "10x10"),
    ("snap_1798052645810.png", "16x16"),
]
READER_CASES = [
    ("8x8", "t2_warp_snap_1798052388680.png", "truth_8.txt"),
    ("16x16", "t2_warp_snap_1798052556981.png", "truth_16.txt"),
]


def _res(status, summary, metrics=None, tolerance="", details=None):
    return {
        "status": status,
        "summary": summary,
        "metrics": metrics or {},
        "tolerance": tolerance,
        "details": details or [],
    }


def _project_warp(preferred_id=None):
    """(path, gray) of a saved warped grid from results/T2, or (None, None)."""
    folder = ROOT / "results" / "T2"
    candidates = []
    if preferred_id:
        candidates.append(folder / f"t2_warp_snap_{preferred_id}.png")
    candidates += sorted(folder.glob("t2_warp_snap_*.png"))
    seen = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return path, img
    return None, None


def _project_ink_mask(size=128):
    _, warp = _project_warp("1798052388680")
    if warp is None:
        return None
    y0 = max(0, (warp.shape[0] - size) // 2)
    x0 = max(0, (warp.shape[1] - size) // 2)
    crop = warp[y0:y0 + size, x0:x0 + size]
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


# --------------------------------------------------------------------------- 1
def test_numpy_only_and_theory():
    all_imports = {}
    violations = []
    for name in T6_MODULE_FILES:
        path = T6_DIR / name
        if not path.is_file():
            violations.append(f"{name}: missing")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imports.add(node.module.split(".")[0])
        all_imports[name] = sorted(imports)
        bad = imports - {"numpy"}
        if bad:
            violations.append(f"{name}: imports {sorted(bad)}")
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {a.asname or a.name.split(".")[0] for n in ast.walk(tree)
                  if isinstance(n, ast.Import) for a in n.names}
        used_forbidden = sorted(names & FORBIDDEN_LIBS)
        if used_forbidden:
            violations.append(f"{name}: references {used_forbidden}")

    theory_path = ROOT / "docs" / "T6_THEORY.md"
    theory_text = theory_path.read_text(encoding="utf-8") if theory_path.is_file() else ""
    theory_words = len(theory_text.split())
    qa_count = sum(1 for line in theory_text.splitlines()
                   if line.startswith("**") and line.rstrip().endswith("?**"))
    if not theory_path.is_file() or theory_words < 100 or qa_count < 4:
        violations.append("docs/T6_THEORY.md missing or too short")

    # T6.2 asks for NumPy-vectorized inverse warping without loops over pixels.
    loop_nodes = 0
    try:
        warp_tree = ast.parse((T6_DIR / "warp.py").read_text(encoding="utf-8"))
        for node in ast.walk(warp_tree):
            if isinstance(node, ast.FunctionDef) and node.name == "inverse_warp_bilinear":
                loop_nodes = sum(isinstance(n, (ast.For, ast.AsyncFor, ast.While))
                                 for n in ast.walk(node))
    except OSError:
        pass

    metrics = {
        "module_files_checked": len(T6_MODULE_FILES),
        "non_numpy_imports": len(violations),
        "theory_exists": int(theory_path.is_file()),
        "theory_words": theory_words,
        "theory_questions": qa_count,
        "warp_pixel_loop_nodes": loop_nodes,
    }
    details = [f"{name}: imports={imports}" for name, imports in all_imports.items()]
    details += violations
    tolerance = ("5 module files must import/call NumPy only; docs/T6_THEORY.md present (>=100 words, "
                 ">=4 questions); T6.2 warp pixel loops should be 0 (reported as WARN)")
    if violations:
        return _res("FAIL", "; ".join(violations), metrics, tolerance, details)
    if loop_nodes > 0:
        return _res("WARN",
                    f"NumPy-only modules and docs/T6_THEORY.md OK, but inverse_warp_bilinear "
                    f"has {loop_nodes} loop(s) (T6.2 requires NumPy vectorization without pixel loops)",
                    metrics, tolerance, details)
    return _res("PASS", "NumPy-only modules, vectorized warp and docs/T6_THEORY.md OK",
                metrics, tolerance, details)


# --------------------------------------------------------------------------- 2
def test_homography_dlt_vs_cv2():
    cases, skipped = [], []
    for name, label in SNAPSHOT_CASES:
        path = ROOT / "data" / "photos" / name
        if not path.is_file():
            skipped.append(f"{name}: snapshot missing")
            continue
        img = cv2.imread(str(path))
        if img is None:
            skipped.append(f"{name}: unreadable")
            continue
        res = detect_grid(img)
        if not res.found:
            skipped.append(f"{name}: grid not detected")
            continue
        quad = np.asarray(res.quad, dtype=np.float64).reshape(4, 2)
        w, h = res.cols * 48.0, res.rows * 48.0
        rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        cases.append((f"{name} ({res.rows}x{res.cols})", quad, rect))
    cases.append(("synthetic_quad",
                  np.array([[120, 60], [610, 95], [560, 560], [70, 500]], np.float64),
                  np.array([[0, 0], [500, 0], [500, 500], [0, 500]], np.float64)))

    worst_corner, worst_dense, lines = 0.0, 0.0, []
    u = np.linspace(0.0, 1.0, 9)
    uu, vv = np.meshgrid(u, u)
    for label, a, b in cases:
        for direction, src, dst in (("fwd", a, b), ("rev", b, a)):
            hs = thom.dlt_homography(src, dst)
            hc = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
            corner_err = float(np.abs(thom.apply_homography(hs, src) - dst).max())
            pts = ((1.0 - vv)[..., None] * ((1.0 - uu)[..., None] * src[0] + uu[..., None] * src[1])
                   + vv[..., None] * ((1.0 - uu)[..., None] * src[3] + uu[..., None] * src[2]))
            pts = pts.reshape(-1, 2)
            got = thom.apply_homography(hs, pts)
            ref = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), hc)
            dense_err = float(np.abs(got - ref.reshape(-1, 2).astype(np.float64)).max())
            worst_corner = max(worst_corner, corner_err)
            worst_dense = max(worst_dense, dense_err)
            lines.append(f"{label} {direction}: corner_err={corner_err:.3g}px "
                         f"dense_diff={dense_err:.3g}px")
    lines += skipped

    tol_corner, tol_dense = 1e-3, 1e-2
    ok = worst_corner <= tol_corner and worst_dense <= tol_dense
    metrics = {
        "point_sets": len(cases),
        "directions_compared": len(cases) * 2,
        "max_corner_reproj_px": round(worst_corner, 8),
        "max_dense_diff_vs_cv2_px": round(worst_dense, 8),
        "snapshots_skipped": len(skipped),
    }
    tolerance = "corner reprojection <= 1e-3 px; dense diff vs cv2.getPerspectiveTransform <= 1e-2 px"
    summary = (f"{len(cases) * 2} DLT directions on {len(cases)} point sets: max corner error "
               f"{worst_corner:.2e} px, max diff vs cv2 {worst_dense:.2e} px")
    return _res("PASS" if ok else "FAIL", summary, metrics, tolerance, lines)


# --------------------------------------------------------------------------- 3
def test_ransac_vs_cv2():
    trials = [(0.20, 11), (0.30, 12), (0.40, 13)]
    worst_diff, worst_agree, worst_med, worst_max = 0, 1.0, 0.0, 0.0
    scratch_ms, cv_ms, lines, ok = 0.0, 0.0, [], True
    for frac, seed in trials:
        rng = np.random.default_rng(seed)
        n = 120
        src = rng.uniform(0.0, 600.0, (n, 2))
        h_true = np.array([[1.03, 0.02, 7.0], [-0.02, 0.97, -4.0], [3e-5, -2e-5, 1.0]])
        clean = thom.apply_homography(h_true, src)
        dst = clean + rng.normal(0.0, 0.4, (n, 2))
        bad = rng.choice(n, int(round(n * frac)), replace=False)
        dst[bad] += rng.uniform(-50.0, 50.0, (len(bad), 2))

        t0 = time.perf_counter()
        hs, inl_s = thom.ransac_homography(src, dst, thresh=2.0, max_iters=2000, seed=0)
        ms_s = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        hc, inl_c = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        ms_c = (time.perf_counter() - t0) * 1000
        scratch_ms += ms_s
        cv_ms += ms_c
        if hs is None or hc is None:
            ok = False
            lines.append(f"outliers={frac:.0%}: scratch={'ok' if hs is not None else 'None'} "
                         f"cv2={'ok' if hc is not None else 'None'}")
            continue
        a = np.asarray(inl_s).reshape(-1).astype(bool)
        b = np.asarray(inl_c).reshape(-1).astype(bool)
        count_diff = abs(int(a.sum()) - int(b.sum()))
        agree = float((a == b).mean())
        err = np.linalg.norm(thom.apply_homography(hs, src) - clean, axis=1)
        med, mx = float(np.median(err)), float(err.max())
        worst_diff = max(worst_diff, count_diff)
        worst_agree = min(worst_agree, agree)
        worst_med = max(worst_med, med)
        worst_max = max(worst_max, mx)
        lines.append(f"outliers={frac:.0%}: inliers scratch={int(a.sum())} cv2={int(b.sum())} "
                     f"count_diff={count_diff} mask_agree={agree:.3f} "
                     f"clean_err_med={med:.3f}px max={mx:.3f}px "
                     f"time scratch={ms_s:.1f}ms cv2={ms_c:.1f}ms")
        if count_diff > 12 or agree < 0.85 or med > 0.5 or mx > 2.0:
            ok = False

    metrics = {
        "trials": len(trials),
        "worst_inlier_count_diff": worst_diff,
        "worst_inlier_mask_agreement": round(worst_agree, 4),
        "worst_median_true_error_px": round(worst_med, 4),
        "worst_max_true_error_px": round(worst_max, 4),
        "scratch_total_ms": round(scratch_ms, 2),
        "cv2_total_ms": round(cv_ms, 2),
    }
    tolerance = ("inlier count diff <= 12; inlier mask agreement >= 0.85; error vs clean "
                 "projection median <= 0.5 px, max <= 2.0 px")
    summary = (f"3 outlier trials: worst inlier diff {worst_diff}, mask agreement "
               f"{worst_agree:.3f}, clean error median {worst_med:.3f} px max {worst_max:.3f} px")
    return _res("PASS" if ok else "FAIL", summary, metrics, tolerance, lines)


# --------------------------------------------------------------------------- 4
def test_warp_vs_cv2():
    rng = np.random.default_rng(0)
    cases = []
    gray = rng.integers(0, 256, (50, 60), dtype=np.uint8)
    m1 = np.array([[1.10, 0.05, -3.0], [-0.03, 0.95, 2.0], [8e-4, 1e-3, 1.0]])
    cases.append(("gray_border0", gray, m1, (70, 55), 0))
    cases.append(("gray_border17", gray, m1, (70, 55), 17))
    color = rng.integers(0, 256, (50, 60, 3), dtype=np.uint8)
    m2 = np.array([[1.05, 0.08, -2.0], [-0.04, 0.92, 3.0], [-6e-4, 9e-4, 1.0]])
    cases.append(("color_border17", color, m2, (70, 55), 17))

    warp_path, warp_img = _project_warp("1798052388680")
    if warp_img is not None:
        y0, x0 = 80, 80
        if warp_img.shape[0] < y0 + 130 or warp_img.shape[1] < x0 + 130:
            y0, x0 = 0, 0
        crop = warp_img[y0:y0 + 128, x0:x0 + 128]
        m3 = np.array([[1.02, 0.04, 1.5], [-0.02, 0.97, 2.0], [3e-4, -2e-4, 1.0]])
        cases.append((f"project_{warp_path.name}_crop128", crop, m3, (112, 100), 0))

    worst_max, worst_mean, bad_px_total, lines, ok = 0, 0.0, 0, [], True
    for name, img, hmat, dsize, border in cases:
        got = twarp.warp_perspective(img, hmat, dsize, border_value=border)
        bval = border if img.ndim == 2 else (border,) * img.shape[2]
        ref = cv2.warpPerspective(img, hmat, dsize, flags=cv2.INTER_LINEAR, borderValue=bval)
        if got.shape != ref.shape:
            ok = False
            lines.append(f"{name}: SHAPE MISMATCH scratch={got.shape} cv2={ref.shape}")
            continue
        diff = np.abs(got.astype(np.int32) - ref.astype(np.int32))
        mx = int(diff.max()) if diff.size else 0
        mn = float(diff.mean()) if diff.size else 0.0
        bad = int(np.count_nonzero(diff > 1))
        worst_max = max(worst_max, mx)
        worst_mean = max(worst_mean, mn)
        bad_px_total += bad
        lines.append(f"{name}: shape={got.shape} max_diff={mx} mean_diff={mn:.5f} pixels_gt1={bad}")
        if mx > 1 or bad > 0 or mn > 0.05:
            ok = False

    bench = np.zeros((240, 240), np.uint8)
    t0 = time.perf_counter()
    twarp.warp_perspective(bench, m1, (240, 240), border_value=0)
    bench_scratch_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    cv2.warpPerspective(bench, m1, (240, 240), flags=cv2.INTER_LINEAR, borderValue=0)
    bench_cv_ms = (time.perf_counter() - t0) * 1000

    metrics = {
        "cases": len(cases),
        "worst_max_abs_diff": worst_max,
        "worst_mean_abs_diff": round(worst_mean, 5),
        "pixels_with_diff_gt1": bad_px_total,
        "bench_240x240_scratch_ms": round(bench_scratch_ms, 1),
        "bench_240x240_cv2_ms": round(bench_cv_ms, 2),
    }
    tolerance = ("uint8 output vs cv2.warpPerspective(INTER_LINEAR): max |diff| <= 1, "
                 "pixels with |diff| > 1 must be 0, mean |diff| <= 0.05")
    summary = (f"{len(cases)} warp cases: max diff {worst_max}, worst mean {worst_mean:.5f}, "
               f"pixels>1 {bad_px_total}; 240x240 scratch {bench_scratch_ms:.0f} ms vs cv2 {bench_cv_ms:.1f} ms")
    return _res("PASS" if ok else "FAIL", summary, metrics, tolerance, lines)


# --------------------------------------------------------------------------- 5
def test_morphology_vs_cv2():
    masks = []
    ink = _project_ink_mask(128)
    if ink is not None:
        masks.append(("project_ink_128", ink))
    rng = np.random.default_rng(0)
    masks.append(("random_80x100", (rng.random((80, 100)) < 0.45).astype(np.uint8) * 255))
    kernels = [
        ("ellipse5", cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)).astype(np.uint8)),
        ("rect3x5", np.ones((3, 5), np.uint8)),
        ("cross3", np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)),
    ]
    ops = [
        ("erode", tmorph.erode, lambda m, k: cv2.erode(m, k)),
        ("dilate", tmorph.dilate, lambda m, k: cv2.dilate(m, k)),
        ("opening", tmorph.opening, lambda m, k: cv2.morphologyEx(m, cv2.MORPH_OPEN, k)),
        ("closing", tmorph.closing, lambda m, k: cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)),
    ]
    checks, mismatches, worst, lines, ok = 0, 0, 0, [], True
    for mname, mask in masks:
        for kname, kernel in kernels:
            for oname, mine, ref_fn in ops:
                checks += 1
                got = mine(mask, kernel)
                ref = ref_fn(mask, kernel)
                if got.shape != ref.shape or got.dtype != ref.dtype:
                    ok = False
                    lines.append(f"{mname} {oname} {kname}: dtype/shape mismatch "
                                 f"{got.shape}/{got.dtype} vs {ref.shape}/{ref.dtype}")
                    continue
                diff = int(np.count_nonzero(got != ref))
                mismatches += diff
                worst = max(worst, diff)
                if diff:
                    ok = False
                    lines.append(f"{mname} {oname} {kname}: {diff} differing pixels")
    lines.append(f"{checks} checks ({len(masks)} masks x {len(kernels)} kernels x 4 operations), "
                 f"{mismatches} differing pixels total")
    metrics = {
        "checks": checks,
        "differing_pixels_total": mismatches,
        "worst_check_differing_pixels": worst,
    }
    tolerance = "exact match with cv2.erode/dilate/morphologyEx for every mask, kernel and operation"
    summary = f"{checks} morphology checks vs OpenCV: {mismatches} differing pixels (worst {worst})"
    return _res("PASS" if ok else "FAIL", summary, metrics, tolerance, lines)


# --------------------------------------------------------------------------- 6
def test_components_vs_cv2():
    masks = []
    ink = _project_ink_mask(128)
    if ink is not None:
        masks.append(("project_ink_128", ink))
    rng = np.random.default_rng(0)
    masks.append(("random_100x80", (rng.random((80, 100)) < 0.40).astype(np.uint8) * 255))
    masks.append(("zeros_40x40", np.zeros((40, 40), np.uint8)))
    masks.append(("ones_40x40", np.full((40, 40), 255, np.uint8)))

    checks, bad_checks = 0, 0
    stats_diff, cent_diff = 0, 0.0
    lines, ok = [], True
    timing = {}
    for mname, mask in masks:
        binary = mask != 0
        for conn in (4, 8):
            checks += 1
            n_s, lab_s, stats_s, cent_s = tcomp.connected_components(binary, connectivity=conn)
            n_c, lab_c, stats_c, cent_c = cv2.connectedComponentsWithStats(
                binary.astype(np.uint8), connectivity=conn)
            problems = []
            if int(n_s) != int(n_c):
                problems.append(f"count scratch={n_s} cv2={n_c}")
            if not np.array_equal((lab_s == 0), (lab_c == 0)):
                problems.append("background mask differs")
            mapping = {}
            if int(n_s) == int(n_c):
                for i in range(1, int(n_s)):
                    vals = np.unique(lab_c[lab_s == i])
                    if vals.size != 1:
                        problems.append(f"label {i} splits into {vals.size} cv2 labels")
                        break
                    mapping[i] = int(vals[0])
                if len(set(mapping.values())) != int(n_s) - 1:
                    problems.append("label mapping is not one-to-one")
            s_s = np.asarray(stats_s, dtype=np.int64)
            s_c = np.asarray(stats_c, dtype=np.int64)
            if s_s.shape != s_c.shape:
                problems.append(f"stats shape {s_s.shape} vs {s_c.shape}")
            else:
                d = []
                # OpenCV fills the background row with a sentinel (-1, INT_MAX, 0, 0, 0)
                # when there are no background pixels, so only its area is comparable.
                bg_area_ok = int(s_s[0, 4]) == int(s_c[0, 4])
                if not bg_area_ok:
                    d.append(abs(int(s_s[0, 4]) - int(s_c[0, 4])))
                elif int(s_s[0, 4]) > 0:
                    d.append(int(np.abs(s_s[0] - s_c[0]).max()))
                d += [int(np.abs(s_s[i] - s_c[j]).max()) for i, j in mapping.items()]
                md = max(d) if d else 0
                stats_diff = max(stats_diff, md)
                if md:
                    problems.append(f"stats max diff {md}")
            if int(n_s) == int(n_c):
                cd = [float(np.abs(np.asarray(cent_s[i]) - np.asarray(cent_c[j])).max())
                      for i, j in mapping.items()]
                mc = max(cd) if cd else 0.0
                cent_diff = max(cent_diff, mc)
                if mc > 1e-6:
                    problems.append(f"centroid max diff {mc:.3g}")
            if problems:
                ok = False
                bad_checks += 1
                lines.append(f"{mname} conn{conn}: FAIL - " + "; ".join(problems))
            else:
                lines.append(f"{mname} conn{conn}: OK labels={n_s - 1} (background + {n_s - 1} blobs)")

    rand_mask = np.asarray(masks[1][1] != 0)
    t0 = time.perf_counter()
    tcomp.connected_components(rand_mask, connectivity=8)
    timing["scratch_ms_random100x80_conn8"] = round((time.perf_counter() - t0) * 1000, 2)
    t0 = time.perf_counter()
    cv2.connectedComponentsWithStats(rand_mask.astype(np.uint8), connectivity=8)
    timing["cv2_ms_random100x80_conn8"] = round((time.perf_counter() - t0) * 1000, 3)

    metrics = {
        "checks": checks,
        "failed_checks": bad_checks,
        "stats_max_abs_diff": int(stats_diff),
        "centroid_max_abs_diff": round(float(cent_diff), 9),
        **timing,
    }
    tolerance = ("same component count and pixel partition (up to label numbering) as "
                 "cv2.connectedComponentsWithStats for 4/8 connectivity; stats exact (empty "
                 "background area only, since cv2 uses a sentinel row there); centroids <= 1e-6")
    summary = (f"{checks} CCL checks: {bad_checks} failed; stats max diff {stats_diff}, "
               f"centroid max diff {cent_diff:.2e}")
    return _res("PASS" if ok else "FAIL", summary, metrics, tolerance, lines)


# --------------------------------------------------------------------------- 7
def test_ncc_vs_cv2():
    rng = np.random.default_rng(4)
    img = rng.integers(0, 256, (60, 50)).astype(np.float64)
    pairs = [("synthetic_60x50_tpl16", img, img[8:24, 10:26].copy())]
    warp_path, warp_img = _project_warp("1798052388680")
    if warp_img is not None and warp_img.shape[0] >= 128 and warp_img.shape[1] >= 128:
        base = warp_img[:128, :128].astype(np.float64)
        tpl = base[6:38, 6:38].copy()
        if float(tpl.std()) > 5.0:
            pairs.append((f"project_{warp_path.name}_cell0", base, tpl))

    worst_map, worst_mean, same_argmax, shape_ok, ok, lines = 0.0, 0.0, True, True, True, []
    for name, im, tp in pairs:
        got = tmatch.match_template_ccoeff_normed(im, tp)
        ref = cv2.matchTemplate(im.astype(np.float32), tp.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        if got.shape != ref.shape:
            shape_ok = ok = False
            lines.append(f"{name}: shape mismatch {got.shape} vs {ref.shape}")
            continue
        diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
        mx, mn = float(diff.max()), float(diff.mean())
        peak = np.unravel_index(int(np.argmax(got)), got.shape)
        ref_peak = np.unravel_index(int(np.argmax(ref)), ref.shape)
        arg_ok = tuple(int(v) for v in peak) == tuple(int(v) for v in ref_peak)
        # Direct float64 NCC on the winning window: checks the map is accurate itself,
        # independently of OpenCV's float32 accumulation.
        h, w = tp.shape
        py, px = int(peak[0]), int(peak[1])
        direct_diff = abs(float(got[py, px]) - tmatch.ncc(im[py:py + h, px:px + w], tp))
        worst_map, worst_mean = max(worst_map, mx), max(worst_mean, mn)
        same_argmax = same_argmax and bool(arg_ok)
        # cv2.matchTemplate only accepts float32 and accumulates in single precision,
        # so on low-contrast real windows its result drifts ~2e-4 from exact float64 NCC.
        is_project = name.startswith("project_")
        tol_max, tol_mean = (1e-3, 1e-4) if is_project else (1e-4, 1e-5)
        case_ok = mx <= tol_max and mn <= tol_mean and arg_ok and direct_diff <= 1e-5
        ok = ok and case_ok
        lines.append(f"{name}: map shape={got.shape} max_diff={mx:.3e} (tol {tol_max:g}) "
                     f"mean_diff={mn:.3e} peak=({py},{px}) same_argmax={arg_ok} "
                     f"peak_vs_exact_ncc_diff={direct_diff:.2e} -> {'PASS' if case_ok else 'FAIL'}")

    scalar_diff = 0.0
    for i in range(3):
        a = img[0:22, i * 4:i * 4 + 22]
        b = img[12:34, 10 + i * 4:32 + i * 4]
        s = tmatch.ncc(a, b)
        r = float(cv2.matchTemplate(a.astype(np.float32), b.astype(np.float32),
                                    cv2.TM_CCOEFF_NORMED)[0, 0])
        scalar_diff = max(scalar_diff, abs(s - r))
    lines.append(f"scalar ncc vs cv2 on 3 equal-size pairs: max diff {scalar_diff:.3e}")

    z1 = tmatch.match_template_ccoeff_normed(np.full((20, 20), 5.0), rng.random((6, 6)))
    z2 = tmatch.match_template_ccoeff_normed(rng.random((20, 20)), np.full((6, 6), 3.0))
    const_ok = (tmatch.ncc(np.full((8, 8), 7.0), rng.random((8, 8))) == 0.0
                and bool(np.isfinite(z1).all()) and bool(np.isfinite(z2).all())
                and float(np.abs(z1).max()) == 0.0 and float(np.abs(z2).max()) == 0.0)
    lines.append(f"zero-variance handling (scalar + both map inputs) -> 0 and finite: {const_ok}")

    ok = (shape_ok and ok and scalar_diff <= 1e-5 and same_argmax and const_ok)
    metrics = {
        "map_cases": len(pairs),
        "map_max_abs_diff": round(worst_map, 9),
        "map_mean_abs_diff": round(worst_mean, 9),
        "peak_location_matches_cv2": int(same_argmax),
        "scalar_max_abs_diff": round(scalar_diff, 9),
        "zero_variance_returns_zero": int(const_ok),
    }
    tolerance = ("NCC map vs cv2.matchTemplate(TM_CCOEFF_NORMED): synthetic max |diff| <= 1e-4, "
                 "real project warp max |diff| <= 1e-3 (cv2 accumulates in float32) and mean <= 1e-4, "
                 "same peak, peak matches direct float64 ncc <= 1e-5; scalar ncc <= 1e-5; "
                 "zero-variance inputs return finite 0")
    summary = (f"{len(pairs)} maps: max diff {worst_map:.2e}, peak matches={same_argmax}; "
               f"scalar max diff {scalar_diff:.2e}; zero-variance ok={const_ok}")
    return _res("PASS" if ok else "FAIL", summary, metrics, tolerance, lines)


# --------------------------------------------------------------------------- 8
def test_t6_reader_vs_main():
    chosen = None
    for label, warp_name, truth_name in READER_CASES:
        warp_path = ROOT / "results" / "T2" / warp_name
        truth_path = ROOT / "data" / "truth" / truth_name
        if warp_path.is_file() and truth_path.is_file():
            chosen = (label, warp_path, truth_path)
            break
    if chosen is None:
        raise FileNotFoundError(
            "Need a saved warp results/T2/t2_warp_snap_*.png and its truth file in data/truth/ "
            "(e.g. run experiments/t2_demo.py and t3_report.py first)")
    label, warp_path, truth_path = chosen
    warp = cv2.imread(str(warp_path), cv2.IMREAD_GRAYSCALE)
    if warp is None:
        raise IOError(f"cannot read {warp_path}")
    truth = [line.strip().upper() for line in truth_path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    rows, cols = warp.shape[0] // 48, warp.shape[1] // 48
    if len(truth) != rows or any(len(row) != cols for row in truth):
        raise ValueError(f"truth {len(truth)} rows does not match warp grid {rows}x{cols}")

    main_reader, t6_reader = LetterReader(), T6LetterReader()
    t0 = time.perf_counter()
    main_grid = main_reader.read_grid(warp, 48)
    main_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    t6_grid = t6_reader.read_grid(warp, 48)
    t6_ms = (time.perf_counter() - t0) * 1000

    def accuracy(grid):
        return sum(bool(grid[r][c]) and grid[r][c][0][0] == truth[r][c]
                   for r in range(rows) for c in range(cols))

    total = rows * cols
    main_ok, t6_ok = accuracy(main_grid), accuracy(t6_grid)
    top1_same = sum((main_grid[r][c][0][0] if main_grid[r][c] else "") ==
                    (t6_grid[r][c][0][0] if t6_grid[r][c] else "")
                    for r in range(rows) for c in range(cols))
    main_acc = 100.0 * main_ok / total
    t6_acc = 100.0 * t6_ok / total
    drop = main_acc - t6_acc
    agree = 100.0 * top1_same / total
    ok = (t6_acc >= main_acc - 5.0) and t6_acc >= 85.0

    metrics = {
        "grid": f"{rows}x{cols}",
        "cells": total,
        "main_accuracy_percent": round(main_acc, 2),
        "t6_accuracy_percent": round(t6_acc, 2),
        "accuracy_drop_pp": round(drop, 2),
        "top1_agreement_percent": round(agree, 2),
        "main_read_ms": round(main_ms, 1),
        "t6_read_ms": round(t6_ms, 1),
        "t6_time_vs_main": round(t6_ms / main_ms, 2) if main_ms > 0 else None,
    }
    tolerance = ("T6 reader top-1 accuracy >= main reader accuracy - 5 percentage points and "
                 ">= 85% on the same saved warp (speed is only reported)")
    summary = (f"grid {rows}x{cols}: T6 {t6_ok}/{total} ({t6_acc:.1f}%) vs main {main_ok}/{total} "
               f"({main_acc:.1f}%), top-1 agreement {agree:.1f}%, time T6 {t6_ms:.0f} ms vs main {main_ms:.0f} ms")
    details = [
        f"warp: {warp_path.relative_to(ROOT)}",
        f"truth: {truth_path.relative_to(ROOT)}",
    ]
    return _res("PASS" if ok else "FAIL", summary, metrics, tolerance, details)


TESTS = [
    ("numpy_only_and_theory", test_numpy_only_and_theory),
    ("homography_dlt_vs_cv2", test_homography_dlt_vs_cv2),
    ("ransac_vs_cv2", test_ransac_vs_cv2),
    ("warp_vs_cv2", test_warp_vs_cv2),
    ("morphology_vs_cv2", test_morphology_vs_cv2),
    ("components_vs_cv2", test_components_vs_cv2),
    ("ncc_vs_cv2", test_ncc_vs_cv2),
    ("t6_reader_vs_main", test_t6_reader_vs_main),
]


# --------------------------------------------------------------------- reporting
def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _md(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def run_all():
    results = []
    for name, fn in TESTS:
        t0 = time.perf_counter()
        try:
            out = fn() or {}
            res = {
                "name": name,
                "status": out.get("status", "PASS"),
                "summary": out.get("summary", ""),
                "tolerance": out.get("tolerance", ""),
                "metrics": _jsonable(out.get("metrics", {})),
                "details": [str(d) for d in out.get("details", [])],
            }
        except Exception as exc:  # keep going and save the failure
            res = {
                "name": name, "status": "FAIL", "summary": f"{type(exc).__name__}: {exc}",
                "tolerance": "", "metrics": {}, "details": [traceback.format_exc()],
            }
        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        results.append(res)
        print(f"[{res['status']:4s}] {name} ({res['elapsed_ms']:.1f} ms): {res['summary']}")
    return results


def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    counts = {s: sum(1 for r in results if r["status"] == s) for s in ("PASS", "WARN", "FAIL")}
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "platform": platform.platform(),
        "project_root": str(ROOT),
        "results_dir": str(RESULTS_DIR),
        "summary": counts,
    }
    payload = {**meta, "tests": results}
    (RESULTS_DIR / "t6_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with open(RESULTS_DIR / "t6_results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["test", "status", "elapsed_ms", "summary", "tolerance", "metrics"])
        for r in results:
            metrics = "; ".join(f"{k}={_fmt(v)}" for k, v in r["metrics"].items())
            writer.writerow([r["name"], r["status"], r["elapsed_ms"], r["summary"],
                             r["tolerance"], metrics])

    md = [
        "# T6 Test Results",
        "",
        f"- Generated (UTC): {meta['generated_at']}",
        f"- Environment: Python {meta['python']}, NumPy {meta['numpy']}, OpenCV {meta['opencv']}",
        f"- Summary: **{counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL**",
        "- Run: `.venv\\Scripts\\python.exe tests\\t6\\run_t6_tests.py`",
        "",
        "| Test | Status | Time (ms) | Key result | Tolerance |",
        "|---|---|---:|---|---|",
    ]
    for r in results:
        md.append(f"| `{r['name']}` | {r['status']} | {r['elapsed_ms']:.1f} | "
                  f"{_md(r['summary'])} | {_md(r['tolerance'])} |")
    md += ["", "## Details", ""]
    for r in results:
        md += [f"### `{r['name']}` - {r['status']}", ""]
        if r["metrics"]:
            md += ["- Metrics: " + ", ".join(f"`{k}`={_fmt(v)}" for k, v in r["metrics"].items())]
        if r["tolerance"]:
            md += [f"- Tolerance: {r['tolerance']}"]
        for line in r["details"]:
            md += [f"- {line}"]
        if not r["metrics"] and not r["details"]:
            md += ["- No details."]
        md.append("")
    (RESULTS_DIR / "t6_report.md").write_text("\n".join(md), encoding="utf-8")
    return counts


def main():
    print("T6 tests (t6_scratch vs OpenCV)")
    print(f"Project root: {ROOT}")
    results = run_all()
    counts = save_results(results)
    print()
    print(f"Summary: {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL")
    print(f"Results saved to: {RESULTS_DIR}")
    for name in ("t6_results.json", "t6_results.csv", "t6_report.md"):
        print(f"  - {name}")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
