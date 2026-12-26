"""Offline Arabic template generator for Bonus B1 (run once to create .npz templates).

Generates isolated glyph templates for all 28 Arabic letters across 5 diverse font
families (10 TTF files: regular + bold). Saves BOTH normalized body-only templates
(for Step 1 family matching) and full-glyph templates (as a subtle secondary tie-breaker).

Held-out unseen fonts (cour.ttf, calibri.ttf, trado.ttf, andlso.ttf) are intentionally
EXCLUDED from templates so evaluation tests true cross-font generalization!
"""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from bonus.arabic.alphabet import ARABIC_28, LETTER_INFO
from bonus.arabic.segmentation import extract_body_and_dots, normalize_binary

# 5 distinct families x (regular, bold) = 10 template fonts
TEMPLATE_FONT_NAMES = [
    "arial.ttf", "arialbd.ttf",
    "tahoma.ttf", "tahomabd.ttf",
    "segoeui.ttf", "segoeuib.ttf",
    "times.ttf", "timesbd.ttf",
    "majalla.ttf", "majallab.ttf",
]

# Held-out fonts strictly reserved for evaluation (never added to templates)
HELD_OUT_EVAL_FONTS = [
    "cour.ttf", "courbd.ttf",
    "calibri.ttf", "calibrib.ttf",
    "trado.ttf", "andlso.ttf",
]


def render_arabic_glyph(ch, font_path, canvas=180, font_size=110):
    """Render an isolated Arabic glyph (black ink on white paper, uint8 grayscale)."""
    font = ImageFont.truetype(font_path, font_size)
    im = Image.new("L", (canvas, canvas), 245)
    draw = ImageDraw.Draw(im)
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (canvas - tw) // 2 - bbox[0]
    y = (canvas - th) // 2 - bbox[1]
    draw.text((x, y), ch, fill=20, font=font)
    return np.array(im, dtype=np.uint8)


def build_templates(out_path=None, fonts_dir=None):
    fonts_dir = fonts_dir or os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    out_path = out_path or os.path.join(
        os.path.dirname(__file__), "..", "templates", "arabic_templates.npz"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    body_imgs, full_imgs = [], []
    labels, families, aspects, holes, font_names = [], [], [], [], []
    dot_counts, dot_positions = [], []

    used_fonts = []
    for fn in TEMPLATE_FONT_NAMES:
        fpath = os.path.join(fonts_dir, fn)
        if not os.path.isfile(fpath):
            continue
        used_fonts.append(fn)
        for ch in ARABIC_28:
            img = render_arabic_glyph(ch, fpath)
            seg = extract_body_and_dots(img, target_min_dim=140)
            if seg is None:
                continue
            fam, exp_dc, exp_dp = LETTER_INFO[ch]
            body_imgs.append(normalize_binary(seg.body_mask))
            full_imgs.append(normalize_binary(seg.full_mask))
            labels.append(ch)
            families.append(fam)
            aspects.append(seg.body_aspect)
            holes.append(seg.body_holes)
            font_names.append(fn)
            dot_counts.append(exp_dc)
            dot_positions.append(exp_dp)

    if not body_imgs:
        raise RuntimeError("No Arabic templates were generated. Check font paths.")

    np.savez_compressed(
        out_path,
        body_images=np.array(body_imgs, dtype=np.uint8),
        full_images=np.array(full_imgs, dtype=np.uint8),
        labels=np.array(labels),
        families=np.array(families),
        aspects=np.array(aspects, dtype=np.float32),
        holes=np.array(holes, dtype=np.int32),
        dot_counts=np.array(dot_counts, dtype=np.int32),
        dot_positions=np.array(dot_positions),
        font_names=np.array(font_names),
        used_fonts=np.array(used_fonts),
    )
    print(f"Saved {len(body_imgs)} Arabic templates from {len(used_fonts)} fonts -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_templates()
