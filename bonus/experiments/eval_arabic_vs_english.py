"""Reproducible Bonus B1 evaluation: Arabic vs English under comparable synthetic conditions.

Outputs under `results/bonus/`:
    b1_eval_summary.json
    b1_arabic_confusion_heldout.csv
    b1_arabic_confusion_seen.csv
    b1_english_confusion_comparable.csv
    b1_arabic_per_letter.csv
    b1_resolution_sensitivity.csv
    b1_blur_sensitivity.csv
    b1_missing_dot_analysis.csv
    b1_family_errors.csv
    b1_confusion_compare.png
    b1_sensitivity_plots.png

Evaluation type: SYNTHETIC (rendered isolated glyphs with controlled resolution, blur,
and dot-removal perturbations). Clearly separated from file-based puzzle tests and live
camera tests.
"""
import csv
import json
import os
import string
import sys
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ar_wordsearch.reader import LetterReader
from bonus.arabic.alphabet import ARABIC_28, LETTER_INFO, SPEC_FAMILIES
from bonus.arabic.classifier import ArabicLetterReader
from bonus.arabic.make_templates import (
    HELD_OUT_EVAL_FONTS,
    TEMPLATE_FONT_NAMES,
    render_arabic_glyph,
)
from bonus.arabic.segmentation import extract_body_and_dots

FONTS_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "bonus")

# Held-out English fonts NOT used in core ar_wordsearch/templates.npz (which uses arial/calibri/times)
EN_SEEN_FONTS = ["arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf", "times.ttf", "timesbd.ttf"]
EN_HELD_OUT_FONTS = ["tahoma.ttf", "tahomabd.ttf", "segoeui.ttf", "segoeuib.ttf", "cour.ttf", "courbd.ttf"]


def _render_glyph_cell(ch, font_path, cell_px=48, blur_sigma=0.0):
    img = render_arabic_glyph(ch, font_path, canvas=160, font_size=92)
    cell = cv2.resize(img, (cell_px, cell_px), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0.0:
        cell = cv2.GaussianBlur(cell, (0, 0), blur_sigma)
    return cell


def _eval_reader(reader, alphabet, font_names, cell_px=48, blur_sigma=0.0):
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    k = len(alphabet)
    cm = np.zeros((k, k), dtype=np.int32)
    no_pred = np.zeros(k, dtype=np.int32)
    top3_ok = np.zeros(k, dtype=np.int32)
    totals = np.zeros(k, dtype=np.int32)
    times_ms = []
    dot_ok = dot_total = 0
    is_arabic = (alphabet == ARABIC_28)

    for fn in font_names:
        fpath = os.path.join(FONTS_DIR, fn)
        if not os.path.isfile(fpath):
            continue
        for ch in alphabet:
            cell = _render_glyph_cell(ch, fpath, cell_px=cell_px, blur_sigma=blur_sigma)
            ti = idx_map[ch]
            totals[ti] += 1
            t0 = time.perf_counter()
            if is_arabic:
                det = reader.read_cell_detailed(cell)
                t3 = det["top3"]
                exp_dc = LETTER_INFO[ch][1]
                dot_total += 1
                if det["dot_count"] == exp_dc:
                    dot_ok += 1
            else:
                t3 = reader.read_cell(cell)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            if not t3:
                no_pred[ti] += 1
                continue
            pred = t3[0][0]
            if pred in idx_map:
                cm[ti, idx_map[pred]] += 1
            if ch in [x[0] for x in t3]:
                top3_ok[ti] += 1

    total_n = int(totals.sum())
    correct_n = int(np.trace(cm))
    t3_n = int(top3_ok.sum())
    return {
        "cm": cm,
        "no_pred": no_pred,
        "totals": totals,
        "top3_ok": top3_ok,
        "total": total_n,
        "top1_acc": float(correct_n / max(1, total_n)),
        "top3_acc": float(t3_n / max(1, total_n)),
        "empty_reject_rate": float(no_pred.sum() / max(1, total_n)),
        "dot_count_acc": float(dot_ok / max(1, dot_total)) if is_arabic else None,
        "mean_cell_ms": float(np.mean(times_ms)) if times_ms else 0.0,
        "median_cell_ms": float(np.median(times_ms)) if times_ms else 0.0,
    }


def _save_cm_csv(path, alphabet, cm, no_pred):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + list(alphabet) + ["NONE"])
        for i, ch in enumerate(alphabet):
            w.writerow([ch] + [int(x) for x in cm[i]] + [int(no_pred[i])])


def _eval_missing_dots(reader, font_names, cell_px=48):
    """Explicitly erase the dot components of dotted Arabic letters and measure honest failures."""
    dotted_letters = [ch for ch in ARABIC_28 if LETTER_INFO[ch][1] > 0]
    rows = []
    total_all = kept_top1 = kept_top3 = 0
    for ch in dotted_letters:
        n = c_orig = c_nodot = t3_nodot = 0
        confused = {}
        for fn in font_names:
            fpath = os.path.join(FONTS_DIR, fn)
            if not os.path.isfile(fpath):
                continue
            cell = _render_glyph_cell(ch, fpath, cell_px=cell_px)
            orig_t3 = [x[0] for x in reader.read_cell(cell)]
            seg = extract_body_and_dots(cell)
            if seg is None or not seg.dot_mask.any():
                continue
            n += 1
            if orig_t3 and orig_t3[0] == ch:
                c_orig += 1
            # Reconstruct a white-paper cell containing ONLY the main body (dots erased!)
            body_only = np.where(seg.body_mask > 0, 25, 240).astype(np.uint8)
            body_cell = cv2.resize(body_only, (cell_px, cell_px), interpolation=cv2.INTER_AREA)
            nd_t3 = [x[0] for x in reader.read_cell(body_cell)]
            total_all += 1
            if nd_t3 and nd_t3[0] == ch:
                c_nodot += 1
                kept_top1 += 1
            if ch in nd_t3:
                t3_nodot += 1
                kept_top3 += 1
            pred = nd_t3[0] if nd_t3 else "NONE"
            confused[pred] = confused.get(pred, 0) + 1
        top_conf = max(confused.items(), key=lambda kv: kv[1])[0] if confused else "NONE"
        rows.append({
            "letter": ch,
            "expected_dots": LETTER_INFO[ch][1],
            "samples": n,
            "orig_top1_acc": round(c_orig / max(1, n), 3),
            "no_dot_top1_acc": round(c_nodot / max(1, n), 3),
            "no_dot_top3_acc": round(t3_nodot / max(1, n), 3),
            "most_common_pred_without_dots": top_conf,
        })
    return rows, round(kept_top1 / max(1, total_all), 3), round(kept_top3 / max(1, total_all), 3)


def _family_error_summary(alphabet, cm, no_pred, totals):
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    rows = []
    for fam_name, members in SPEC_FAMILIES.items():
        tot = ok = within_fam = outside_fam = none_cnt = 0
        pairs = {}
        for ch in members:
            ti = idx_map[ch]
            tot += int(totals[ti])
            ok += int(cm[ti, ti])
            none_cnt += int(no_pred[ti])
            for pj, pred_ch in enumerate(alphabet):
                cnt = int(cm[ti, pj])
                if cnt > 0 and pj != ti:
                    if pred_ch in members:
                        within_fam += cnt
                    else:
                        outside_fam += cnt
                    pairs[f"{ch}->{pred_ch}"] = pairs.get(f"{ch}->{pred_ch}", 0) + cnt
        top_err = ", ".join(f"{k}({v})" for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])[:4])
        rows.append({
            "family": fam_name,
            "members": "".join(members),
            "samples": tot,
            "accuracy": round(ok / max(1, tot), 3),
            "within_family_errors": within_fam,
            "outside_family_errors": outside_fam,
            "no_prediction": none_cnt,
            "top_confusions": top_err,
        })
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ar_reader = ArabicLetterReader()
    en_reader = LetterReader()
    EN_26 = string.ascii_uppercase

    print("[1/5] Running Arabic vs English baseline comparisons (48px cell)...")
    ar_seen = _eval_reader(ar_reader, ARABIC_28, TEMPLATE_FONT_NAMES, cell_px=48)
    ar_held = _eval_reader(ar_reader, ARABIC_28, HELD_OUT_EVAL_FONTS, cell_px=48)
    en_seen = _eval_reader(en_reader, EN_26, EN_SEEN_FONTS, cell_px=48)
    en_held = _eval_reader(en_reader, EN_26, EN_HELD_OUT_FONTS, cell_px=48)

    _save_cm_csv(os.path.join(OUT_DIR, "b1_arabic_confusion_seen.csv"),
                 ARABIC_28, ar_seen["cm"], ar_seen["no_pred"])
    _save_cm_csv(os.path.join(OUT_DIR, "b1_arabic_confusion_heldout.csv"),
                 ARABIC_28, ar_held["cm"], ar_held["no_pred"])
    _save_cm_csv(os.path.join(OUT_DIR, "b1_english_confusion_comparable.csv"),
                 EN_26, en_held["cm"], en_held["no_pred"])

    # Per-letter Arabic accuracy table
    pl_rows = []
    for i, ch in enumerate(ARABIC_28):
        s_tot = int(ar_seen["totals"][i])
        h_tot = int(ar_held["totals"][i])
        pl_rows.append({
            "letter": ch,
            "family": LETTER_INFO[ch][0],
            "dots": LETTER_INFO[ch][1],
            "dot_pos": LETTER_INFO[ch][2],
            "seen_top1": round(int(ar_seen["cm"][i, i]) / max(1, s_tot), 3),
            "seen_top3": round(int(ar_seen["top3_ok"][i]) / max(1, s_tot), 3),
            "heldout_top1": round(int(ar_held["cm"][i, i]) / max(1, h_tot), 3),
            "heldout_top3": round(int(ar_held["top3_ok"][i]) / max(1, h_tot), 3),
            "heldout_none": int(ar_held["no_pred"][i]),
        })
    with open(os.path.join(OUT_DIR, "b1_arabic_per_letter.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(pl_rows[0].keys()))
        w.writeheader()
        w.writerows(pl_rows)

    # Family errors (on combined held-out set for honest reporting)
    fam_rows = _family_error_summary(ARABIC_28, ar_held["cm"], ar_held["no_pred"], ar_held["totals"])
    with open(os.path.join(OUT_DIR, "b1_family_errors.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(fam_rows[0].keys()))
        w.writeheader()
        w.writerows(fam_rows)

    print("[2/5] Running cell-resolution sensitivity sweep...")
    res_rows = []
    eval_fonts_res = ["tahoma.ttf", "arial.ttf", "calibri.ttf", "calibrib.ttf", "courbd.ttf"]
    for cpx in (14, 18, 22, 26, 30, 36, 42, 48, 60):
        ar_r = _eval_reader(ar_reader, ARABIC_28, eval_fonts_res, cell_px=cpx)
        en_r = _eval_reader(en_reader, EN_26, ["tahoma.ttf", "arial.ttf", "calibri.ttf", "courbd.ttf"], cell_px=cpx)
        res_rows.append({
            "cell_px": cpx,
            "arabic_top1": round(ar_r["top1_acc"], 4),
            "arabic_top3": round(ar_r["top3_acc"], 4),
            "arabic_dot_acc": round(ar_r["dot_count_acc"], 4),
            "english_top1": round(en_r["top1_acc"], 4),
        })
    with open(os.path.join(OUT_DIR, "b1_resolution_sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res_rows[0].keys()))
        w.writeheader()
        w.writerows(res_rows)

    print("[3/5] Running Gaussian blur sensitivity sweep...")
    blur_rows = []
    for sig in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        ar_b = _eval_reader(ar_reader, ARABIC_28, eval_fonts_res, cell_px=48, blur_sigma=sig)
        en_b = _eval_reader(en_reader, EN_26, ["tahoma.ttf", "arial.ttf", "calibri.ttf", "courbd.ttf"], cell_px=48, blur_sigma=sig)
        blur_rows.append({
            "gaussian_sigma": sig,
            "arabic_top1": round(ar_b["top1_acc"], 4),
            "arabic_top3": round(ar_b["top3_acc"], 4),
            "arabic_dot_acc": round(ar_b["dot_count_acc"], 4),
            "english_top1": round(en_b["top1_acc"], 4),
        })
    with open(os.path.join(OUT_DIR, "b1_blur_sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(blur_rows[0].keys()))
        w.writeheader()
        w.writerows(blur_rows)

    print("[4/5] Running missing-dot error analysis...")
    md_rows, md_t1, md_t3 = _eval_missing_dots(ar_reader, ["tahoma.ttf", "arial.ttf", "calibri.ttf", "segoeui.ttf"], cell_px=48)
    with open(os.path.join(OUT_DIR, "b1_missing_dot_analysis.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(md_rows[0].keys()))
        w.writeheader()
        w.writerows(md_rows)

    print("[5/5] Saving plots and summary JSON...")
    # Side-by-side normalized confusion matrix figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for ax, cm, labels, title in (
        (axes[0], ar_held["cm"], [f"#{i+1}" for i in range(28)],
         f"Arabic Held-Out (6 unseen fonts)\nTop-1: {ar_held['top1_acc']*100:.1f}% | Top-3: {ar_held['top3_acc']*100:.1f}%"),
        (axes[1], en_held["cm"], list(EN_26),
         f"English Held-Out (6 unseen fonts)\nTop-1: {en_held['top1_acc']*100:.1f}% | Top-3: {en_held['top3_acc']*100:.1f}%"),
    ):
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        norm = cm / row_sums
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7, rotation=90)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.colorbar(im, ax=axes, shrink=0.75, label="Row-normalized fraction")
    fig.savefig(os.path.join(OUT_DIR, "b1_confusion_compare.png"), dpi=140)
    plt.close(fig)

    # Sensitivity plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = [r["cell_px"] for r in res_rows]
    axes[0].plot(xs, [r["arabic_top1"] * 100 for r in res_rows], "o-", label="Arabic Top-1")
    axes[0].plot(xs, [r["arabic_top3"] * 100 for r in res_rows], "s--", label="Arabic Top-3")
    axes[0].plot(xs, [r["arabic_dot_acc"] * 100 for r in res_rows], "^:", label="Arabic Dot Count")
    axes[0].plot(xs, [r["english_top1"] * 100 for r in res_rows], "d-", label="English Top-1")
    axes[0].set_title("Resolution Sensitivity (Cell Size vs Accuracy)")
    axes[0].set_xlabel("Cell Size (px)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    bs = [r["gaussian_sigma"] for r in blur_rows]
    axes[1].plot(bs, [r["arabic_top1"] * 100 for r in blur_rows], "o-", label="Arabic Top-1")
    axes[1].plot(bs, [r["arabic_top3"] * 100 for r in blur_rows], "s--", label="Arabic Top-3")
    axes[1].plot(bs, [r["arabic_dot_acc"] * 100 for r in blur_rows], "^:", label="Arabic Dot Count")
    axes[1].plot(bs, [r["english_top1"] * 100 for r in blur_rows], "d-", label="English Top-1")
    axes[1].set_title("Blur Sensitivity (Gaussian sigma vs Accuracy)")
    axes[1].set_xlabel("Gaussian blur sigma")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "b1_sensitivity_plots.png"), dpi=140)
    plt.close(fig)

    # Determine minimum reliable cell size (>= 90% Arabic top-1 & >= 85% dot accuracy)
    min_reliable_px = next(
        (r["cell_px"] for r in res_rows if r["arabic_top1"] >= 0.90 and r["arabic_dot_acc"] >= 0.85),
        None,
    )

    summary = {
        "evaluation_type": "SYNTHETIC_ISOLATED_GLYPHS",
        "cell_px_baseline": 48,
        "arabic_seen": {k: v for k, v in ar_seen.items() if k not in ("cm", "no_pred", "totals", "top3_ok")},
        "arabic_heldout": {k: v for k, v in ar_held.items() if k not in ("cm", "no_pred", "totals", "top3_ok")},
        "english_seen": {k: v for k, v in en_seen.items() if k not in ("cm", "no_pred", "totals", "top3_ok")},
        "english_heldout": {k: v for k, v in en_held.items() if k not in ("cm", "no_pred", "totals", "top3_ok")},
        "estimated_grid_read_ms_10x10": {
            "arabic": round(ar_held["mean_cell_ms"] * 100, 1),
            "english": round(en_held["mean_cell_ms"] * 100, 1),
        },
        "estimated_grid_read_ms_16x16": {
            "arabic": round(ar_held["mean_cell_ms"] * 256, 1),
            "english": round(en_held["mean_cell_ms"] * 256, 1),
        },
        "min_reliable_cell_px_90pct_and_85dot": min_reliable_px,
        "missing_dot_test": {
            "overall_top1_without_dots": md_t1,
            "overall_top3_without_dots": md_t3,
            "note": "Erasing dots severely degrades dotted-letter Top-1 accuracy as expected; dotless siblings absorb errors.",
        },
    }
    with open(os.path.join(OUT_DIR, "b1_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== B1 EVALUATION SUMMARY ===")
    print(f"Arabic SEEN    (10 fonts): Top-1={ar_seen['top1_acc']*100:.1f}%  Top-3={ar_seen['top3_acc']*100:.1f}%  DotAcc={ar_seen['dot_count_acc']*100:.1f}%  mean={ar_seen['mean_cell_ms']:.2f}ms/cell")
    print(f"Arabic HELDOUT  (6 fonts): Top-1={ar_held['top1_acc']*100:.1f}%  Top-3={ar_held['top3_acc']*100:.1f}%  DotAcc={ar_held['dot_count_acc']*100:.1f}%  mean={ar_held['mean_cell_ms']:.2f}ms/cell")
    print(f"English SEEN    (6 fonts): Top-1={en_seen['top1_acc']*100:.1f}%  Top-3={en_seen['top3_acc']*100:.1f}%  mean={en_seen['mean_cell_ms']:.2f}ms/cell")
    print(f"English HELDOUT (6 fonts): Top-1={en_held['top1_acc']*100:.1f}%  Top-3={en_held['top3_acc']*100:.1f}%  mean={en_held['mean_cell_ms']:.2f}ms/cell")
    print(f"Min reliable cell size (>=90% AR top-1 & >=85% dot acc): {min_reliable_px} px")
    print(f"Missing-dot test (dotted letters w/ dots erased): Top-1={md_t1*100:.1f}%  Top-3={md_t3*100:.1f}%")
    print("Saved results to:", OUT_DIR)


if __name__ == "__main__":
    main()
