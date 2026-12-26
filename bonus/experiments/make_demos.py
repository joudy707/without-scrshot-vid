"""Generate printable demonstration puzzles, ground truths, word lists, and synthetic
tilted camera scenes for BOTH Bonus B2 (Free-Path) and Bonus B1 (Arabic), plus combined B1+B2.

Outputs:
    data/words/words_free_path.txt
    data/truth/truth_free_path.json
    data/words/words_ar.txt
    data/truth/truth_ar.json
    data/words/words_ar_free_path.txt
    data/truth/truth_ar_free_path.json
    bonus/demos/puzzle_b2_free_path.png            (printable)
    bonus/demos/puzzle_b1_arabic.png               (printable)
    bonus/demos/puzzle_b1_b2_arabic_free_path.png  (printable)
    bonus/demos/scene_b2_tilted.png                (synthetic tilted camera view)
    bonus/demos/scene_b1_tilted.png                (synthetic tilted camera view)
    bonus/demos/scene_b1_b2_tilted.png             (synthetic tilted camera view)
"""
import json
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from bonus.arabic.alphabet import ARABIC_28
from bonus.visualization.arabic_status import shape_arabic_for_display

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROJECT_ROOT = os.path.join(ROOT, "..")
WORDS_DIR = os.path.join(PROJECT_ROOT, "data", "words")
TRUTH_DIR = os.path.join(PROJECT_ROOT, "data", "truth")
DEMO_DIR = os.path.join(ROOT, "demos")
FONTS_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


def _load_font(name, size):
    p = os.path.join(FONTS_DIR, name)
    return ImageFont.truetype(p, size) if os.path.isfile(p) else ImageFont.load_default()


def _render_sheet(grid, title, words, font_name="tahoma.ttf", cell=76, is_arabic=False):
    """Render a crisp printable Word Search sheet with a clean black rectangular frame
    (fully compatible with core `ar_wordsearch.grid.detect_grid`)."""
    rows, cols = len(grid), len(grid[0])
    gw, gh = cols * cell, rows * cell
    pad_x = 120
    top_y = 140
    bot_h = 240
    W, H = gw + 2 * pad_x, top_y + gh + bot_h

    im = Image.new("RGB", (W, H), (250, 250, 248))
    draw = ImageDraw.Draw(im)

    f_title = _load_font(font_name, 40)
    f_cell = _load_font(font_name, int(cell * 0.56))
    f_word = _load_font(font_name, 28)

    t_disp = shape_arabic_for_display(title) if is_arabic else title
    tb = draw.textbbox((0, 0), t_disp, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) // 2, 48), t_disp, fill=(18, 18, 18), font=f_title)

    # Outer thick black rectangular grid frame (no interior grid lines needed -> cleaner dot detection!)
    margin = 16
    draw.rectangle(
        (pad_x - margin, top_y - margin, pad_x + gw + margin, top_y + gh + margin),
        outline=(0, 0, 0),
        width=7,
    )

    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            bb = draw.textbbox((0, 0), ch, font=f_cell)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            cx = pad_x + c * cell + (cell - tw) // 2 - bb[0]
            cy = top_y + r * cell + (cell - th) // 2 - bb[1]
            draw.text((cx, cy), ch, fill=(15, 15, 15), font=f_cell)

    # Word list footer
    foot_title = shape_arabic_for_display("ابحث عن الكلمات التالية") if is_arabic else "FIND THESE WORDS"
    fb = draw.textbbox((0, 0), foot_title, font=f_word)
    draw.text((pad_x, top_y + gh + 44), foot_title, fill=(30, 30, 30), font=f_word)

    cols_w = 4
    col_step = gw // cols_w
    for i, w in enumerate(words):
        wd = shape_arabic_for_display(w) if is_arabic else w
        wx = pad_x + (i % cols_w) * col_step
        wy = top_y + gh + 94 + (i // cols_w) * 44
        draw.text((wx, wy), wd, fill=(25, 25, 25), font=f_word)

    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _render_tilted_scene(sheet, angle=11, tilt=0.16, out=(1280, 720), noise=2.5):
    h, w = sheet.shape[:2]
    scale = 0.88 * out[1] / float(np.hypot(w, h) * 0.78)
    ctr = np.array([out[0] / 2.0, out[1] / 2.0])
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - np.array([w / 2.0, h / 2.0])
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = corners.copy()
    pts[:2, 0] *= (1.0 - tilt)
    pts[:2, 1] *= (1.0 - tilt * 0.45)
    dst = (pts * scale) @ R.T + ctr
    M = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst.astype(np.float32)
    )
    rng = np.random.default_rng(7)
    bg = np.full((out[1], out[0], 3), (82, 118, 152), np.uint8)
    bg = cv2.add(bg, rng.integers(0, 18, bg.shape, dtype=np.uint8))
    warp = cv2.warpPerspective(sheet, M, out, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, out)
    res = np.where(mask[..., None] > 0, warp, bg)
    res = np.clip(res.astype(np.float32) + rng.normal(0, noise, res.shape), 0, 255).astype(np.uint8)
    return res


def _build_b2_demo():
    # 10x10 English Free-Path demo with bent words + explicit multi-path "PATH" + absent "ABSENT"
    grid = [list(r) for r in [
        "CXVQZJGWKL",
        "RAMEXBYHPN",
        "ZQWEYJATKU",
        "JPKXRVHWBG",
        "FLITQCGZDM",
        "WNREOJVXSY",
        "BZMKUFDWQP",
        "GHIXYCZBVR",
        "QJWTSNKLMX",
        "YUZFGDHJQW",
    ]]
    paths = {
        # Bent CAMERA: (0,0)C -> (1,1)A -> (1,2)M -> (1,3)E -> (1,0)? No, let's plant clean exact paths!
    }
    rng = np.random.default_rng(123)
    filler = "JQWXZKVBG"
    grid = [[filler[int(rng.integers(len(filler)))] for _ in range(10)] for _ in range(10)]

    planted = {
        "CAMERA": [(0, 0), (0, 1), (1, 2), (2, 2), (3, 1), (4, 1)],  # bends down-right then down-left then down
        "PIXEL":  [(0, 5), (1, 5), (2, 6), (2, 7), (1, 8)],           # bends down -> diag -> right -> up-right
        "KERNEL": [(5, 0), (6, 0), (6, 1), (5, 2), (4, 3), (3, 4)],   # snakes up-right
        "FILTER": [(8, 0), (8, 1), (7, 2), (7, 3), (8, 4), (8, 5)],   # bends up then down
        "MATRIX": [(4, 6), (5, 6), (5, 7), (6, 8), (7, 8), (8, 8)],   # staircase bend
        "VISION": [(1, 3), (2, 3), (3, 3), (3, 2), (2, 1), (2, 0)],   # L-shape with U-turn
        # Multi-path diamond for "PATH" (at least 2 valid distinct paths!)
        "PATH":   [(7, 5), (6, 5), (6, 6), (7, 6)],
    }
    for word, cells in planted.items():
        for ch, (r, c) in zip(word, cells):
            grid[r][c] = ch
    # Duplicate 'A' and 'T' symmetrically so PATH has multiple valid paths!
    grid[6][5] = "A"
    grid[7][5] = "P"
    grid[7][6] = "A"
    grid[6][6] = "T"
    grid[5][6] = "H"
    # Wait: overwrite (5,6) carefully: move MATRIX down or shift PATH to (8,7)/(9,7)/(8,8)/(9,8)
    # Better: restore MATRIX and put PATH diamond cleanly at rows 8..9, cols 6..9 (no overlap!)
    grid[5][6] = "A"
    grid[6][5] = filler[0]
    grid[7][5] = filler[1]
    grid[7][6] = filler[2]
    grid[6][6] = filler[3]
    # Re-apply MATRIX
    for ch, (r, c) in zip("MATRIX", planted["MATRIX"]):
        grid[r][c] = ch
    # Clean 2x2+1 diamond for PATH at bottom-center (cols 6..7, rows 8..9 -> actually cols 3..4, rows 5..6? Let's use (0,7)-(1,8)):
    # (0,7)=P, (0,8)=A, (1,7)=A, (1,8)=T -> no overlap with PIXEL at (1,8)=L! Use (8,7)? MATRIX ends at (8,8)=X.
    # Put clean diamond at bottom-left-ish rows 9: (9,0)=P,(9,1)=A,(9,2)=T,(9,3)=H? Needs 2 rows: rows 8..9 cols 6..7!
    # Check occupancy of rows 8..9 cols 6..7 -> completely free! Wait (8,5)=R, (8,8)=X. So (8,6),(8,7),(9,6),(9,7) are FREE!
    grid[9][6] = "P"
    grid[8][6] = "A"
    grid[9][7] = "A"
    grid[8][7] = "T"
    grid[7][7] = "H"  # Free? Let's check: MATRIX=(4,6),(5,6),(5,7),(6,8),(7,8),(8,8). Yes (7,7) is FREE!
    # Now PATH has TWO distinct paths:
    #   (9,6)P -> (8,6)A -> (8,7)T -> (7,7)H
    #   (9,6)P -> (9,7)A -> (8,7)T -> (7,7)H
    planted["PATH"] = [(9, 6), (8, 6), (8, 7), (7, 7)]

    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "MATRIX", "VISION", "PATH", "ABSENT"]
    return grid, words, planted


def _build_b1_arabic_demo():
    # 10x10 Arabic straight-line 8-direction demo (isolated letters, tahoma.ttf)
    rng = np.random.default_rng(456)
    filler = "وهرعدلطك"
    grid = [[filler[int(rng.integers(len(filler)))] for _ in range(10)] for _ in range(10)]
    planted = {
        "كتاب":   [(0, 8), (0, 7), (0, 6), (0, 5)],           # RTL horizontal (0, -1)
        "شمس":    [(2, 7), (2, 6), (2, 5)],                   # RTL horizontal (0, -1)
        "قلم":    [(1, 2), (2, 2), (3, 2)],                   # vertical down (1, 0)
        "بحر":    [(4, 4), (5, 5), (6, 6)],                   # diagonal down-right (1, 1)
        "نور":    [(8, 3), (7, 2), (6, 1)],                   # diagonal up-left (-1, -1)
        "بيت":    [(4, 9), (4, 8), (4, 7)],                   # RTL horizontal (0, -1)
        "جبل":    [(7, 8), (7, 7), (7, 6)],                   # RTL horizontal (0, -1)
        "صقر":    [(9, 4), (9, 5), (9, 6)],                   # LTR horizontal (0, 1)
    }
    for word, cells in planted.items():
        for ch, (r, c) in zip(word, cells):
            grid[r][c] = ch
    words = ["كتاب", "شمس", "قلم", "بحر", "نور", "بيت", "جبل", "صقر", "غائب"]
    return grid, words, planted


def _build_b1_b2_demo():
    # 10x10 Arabic FREE-PATH demo (bent Arabic words + multi-path "قمر")
    rng = np.random.default_rng(789)
    filler = "دذرطوزعك"
    grid = [[filler[int(rng.integers(len(filler)))] for _ in range(10)] for _ in range(10)]
    planted = {
        "كتاب": [(0, 9), (1, 8), (1, 7), (2, 6)],
        "شمس":  [(3, 2), (4, 2), (4, 3)],
        "بحر":  [(6, 1), (7, 2), (8, 1)],
        "نور":  [(0, 2), (0, 3), (1, 4)],
        "بيت":  [(5, 8), (6, 7), (7, 7)],
        "قمر":  [(8, 6), (8, 5), (7, 4)],
    }
    for word, cells in planted.items():
        for ch, (r, c) in zip(word, cells):
            grid[r][c] = ch
    # Add second 'م' at (7,5) so قمر has 2 valid free paths!
    grid[7][5] = "م"
    words = ["كتاب", "شمس", "بحر", "نور", "بيت", "قمر", "غائب"]
    return grid, words, planted


def main():
    os.makedirs(WORDS_DIR, exist_ok=True)
    os.makedirs(TRUTH_DIR, exist_ok=True)
    os.makedirs(DEMO_DIR, exist_ok=True)

    # B2 English Free-Path
    g2, w2, p2 = _build_b2_demo()
    with open(os.path.join(WORDS_DIR, "words_free_path.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(w2) + "\n")
    with open(os.path.join(TRUTH_DIR, "truth_free_path.json"), "w", encoding="utf-8") as f:
        json.dump({"grid": ["".join(r) for r in g2], "words": w2, "sample_paths": p2}, f, indent=2)
    s2 = _render_sheet(g2, "WORD SEARCH - FREE PATH (B2)", w2, font_name="arialbd.ttf", cell=76, is_arabic=False)
    cv2.imwrite(os.path.join(DEMO_DIR, "puzzle_b2_free_path.png"), s2)
    cv2.imwrite(os.path.join(DEMO_DIR, "scene_b2_tilted.png"), _render_tilted_scene(s2, angle=9, tilt=0.14))

    # B1 Arabic Straight-Line
    g1, w1, p1 = _build_b1_arabic_demo()
    with open(os.path.join(WORDS_DIR, "words_ar.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(w1) + "\n")
    with open(os.path.join(TRUTH_DIR, "truth_ar.json"), "w", encoding="utf-8") as f:
        json.dump({"grid": ["".join(r) for r in g1], "words": w1, "paths": p1}, f, indent=2, ensure_ascii=False)
    s1 = _render_sheet(g1, "لعبة البحث عن الكلمات", w1, font_name="tahoma.ttf", cell=78, is_arabic=True)
    cv2.imwrite(os.path.join(DEMO_DIR, "puzzle_b1_arabic.png"), s1)
    cv2.imwrite(os.path.join(DEMO_DIR, "scene_b1_tilted.png"), _render_tilted_scene(s1, angle=-7, tilt=0.12))

    # Combined B1 + B2 Arabic Free-Path
    g3, w3, p3 = _build_b1_b2_demo()
    with open(os.path.join(WORDS_DIR, "words_ar_free_path.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(w3) + "\n")
    with open(os.path.join(TRUTH_DIR, "truth_ar_free_path.json"), "w", encoding="utf-8") as f:
        json.dump({"grid": ["".join(r) for r in g3], "words": w3, "sample_paths": p3}, f, indent=2, ensure_ascii=False)
    s3 = _render_sheet(g3, "وصلة عربية - مسارات حرة", w3, font_name="tahoma.ttf", cell=78, is_arabic=True)
    cv2.imwrite(os.path.join(DEMO_DIR, "puzzle_b1_b2_arabic_free_path.png"), s3)
    cv2.imwrite(os.path.join(DEMO_DIR, "scene_b1_b2_tilted.png"), _render_tilted_scene(s3, angle=6, tilt=0.12))

    print("Generated all demo puzzles, word lists, ground truths, and tilted scenes!")


if __name__ == "__main__":
    main()
