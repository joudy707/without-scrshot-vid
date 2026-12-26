"""Unicode / Arabic-capable status bar rendering for OpenCV frames.

OpenCV's built-in `cv2.putText` only supports ASCII Hershey fonts. For Bonus B1
(Arabic words), this module renders the status bar using Pillow + a system Arabic
TTF font, with a small pure-Python contextual-joining shaper so Arabic words look
legible right-to-left WITHOUT adding external OCR or ML dependencies.

Note: Logical word strings inside the search engine are NEVER modified or reversed.
Shaping/RTL reversal occurs strictly inside visual rendering here.
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.overlay import word_color

# Minimal Unicode Presentation Forms-B table: (isolated, final, initial, medial)
_ARABIC_FORMS = {
    "\u0627": ("\uFE8D", "\uFE8E", None, None),         # ا
    "\u0628": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"), # ب
    "\u062A": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"), # ت
    "\u062B": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"), # ث
    "\u062C": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"), # ج
    "\u062D": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"), # ح
    "\u062E": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"), # خ
    "\u062F": ("\uFEA9", "\uFEAA", None, None),         # د
    "\u0630": ("\uFEAB", "\uFEAC", None, None),         # ذ
    "\u0631": ("\uFEAD", "\uFEAE", None, None),         # ر
    "\u0632": ("\uFEAF", "\uFEB0", None, None),         # ز
    "\u0633": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"), # س
    "\u0634": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"), # ش
    "\u0635": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"), # ص
    "\u0636": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"), # ض
    "\u0637": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"), # ط
    "\u0638": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"), # ظ
    "\u0639": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"), # ع
    "\u063A": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"), # غ
    "\u0641": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"), # ف
    "\u0642": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"), # ق
    "\u0643": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"), # ك
    "\u0644": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"), # ل
    "\u0645": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"), # م
    "\u0646": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"), # ن
    "\u0647": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"), # ه
    "\u0648": ("\uFEED", "\uFEEE", None, None),         # و
    "\u064A": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"), # ي
    # Display-only support for common Arabic title/footer glyphs (does NOT alter B1 28-letter alphabet)
    "\u0629": ("\uFE93", "\uFE94", None, None),         # ة
    "\u0623": ("\uFE83", "\uFE84", None, None),         # أ
    "\u0625": ("\uFE87", "\uFE88", None, None),         # إ
    "\u0622": ("\uFE81", "\uFE82", None, None),         # آ
    "\u0649": ("\uFEEF", "\uFEF0", None, None),         # ى
    "\u0626": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"), # ئ
}

_FONT_CACHE = {}


def _find_arabic_font(size=20):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font = None
    for path in candidates:
        if os.path.isfile(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _has_arabic(text):
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def _shape_single_word(word):
    n = len(word)
    shaped = []
    for i, ch in enumerate(word):
        forms = _ARABIC_FORMS.get(ch)
        if forms is None:
            shaped.append(ch)
            continue
        prev_joins = (i > 0 and word[i - 1] in _ARABIC_FORMS
                      and _ARABIC_FORMS[word[i - 1]][2] is not None)
        next_joins = (i + 1 < n and word[i + 1] in _ARABIC_FORMS
                      and forms[2] is not None)
        if prev_joins and next_joins and forms[3] is not None:
            shaped.append(forms[3])
        elif prev_joins and forms[1] is not None:
            shaped.append(forms[1])
        elif next_joins and forms[2] is not None:
            shaped.append(forms[2])
        else:
            shaped.append(forms[0])
    return "".join(reversed(shaped))


def shape_arabic_for_display(text):
    """Shape logical Arabic word(s) into visual presentation order (RTL) for PIL rendering.

    Handles single words, multi-word Arabic titles, and preserves ASCII suffixes
    like '?' or ' [1/2]' intact.
    """
    if not _has_arabic(text):
        return text
    # Separate trailing ASCII status suffixes like " [1/2]" or "?"
    suffix = ""
    core = text
    for marker in (" [", "?"):
        pos = core.find(marker)
        if pos != -1:
            suffix = core[pos:] + suffix
            core = core[:pos]
    tokens = core.split(" ")
    if len(tokens) == 1:
        return _shape_single_word(tokens[0]) + suffix
    shaped_tokens = [
        _shape_single_word(tok) if _has_arabic(tok) else tok
        for tok in tokens
    ]
    return " ".join(reversed(shaped_tokens)) + suffix


_BAR_CACHE = {"key": None, "bgr_u8": None, "bar_h": 0}


def render_status_bar_unicode(frame, words, found, state, fps, overlay=None, extra_hint=""):
    """Draw a cached semi-transparent bottom status bar supporting English and Arabic words."""
    h, w = frame.shape[:2]
    items_key = []
    for word in words:
        m = found.get(word)
        ok = bool(m)
        label = word + ("?" if ok and m.get("doubt") else "")
        if ok and overlay is not None and hasattr(overlay, "active_path_label"):
            label += overlay.active_path_label(word, found)
        items_key.append((label, ok))

    fps_int = int(round(fps))
    cache_key = (w, tuple(items_key), str(state), fps_int, str(extra_hint))
    if cache_key == _BAR_CACHE["key"] and _BAR_CACHE["bgr_u8"] is not None:
        bar_h = _BAR_CACHE["bar_h"]
        y_top = max(0, h - bar_h)
        roi = frame[y_top:h, 0:w]
        # Fast uint8 SIMD blend (cv2.addWeighted ~0.25 ms vs float32 numpy ~4.6 ms!)
        cv2.addWeighted(roi, 0.22, _BAR_CACHE["bgr_u8"], 1.0, 0.0, dst=roi)
        return

    font = _find_arabic_font(19)
    font_small = _find_arabic_font(16)
    font_state = _find_arabic_font(16)

    items = [
        (shape_arabic_for_display(label), ok, word_color(i))
        for i, (label, ok) in enumerate(items_key)
    ]

    dummy = Image.new("RGB", (10, 10))
    ddraw = ImageDraw.Draw(dummy)
    right_margin = 248
    lines, cur, width = [], [], 12
    max_w = w - right_margin
    for disp, ok, col in items:
        bbox = ddraw.textbbox((0, 0), disp, font=font)
        tw = bbox[2] - bbox[0]
        need = 26 + tw + 18
        if width + need > max_w and cur:
            lines.append(cur)
            cur, width = [], 12
        cur.append((disp, ok, col, tw))
        width += need
    if cur:
        lines.append(cur)

    row_h = 30
    bar_h = 18 + row_h * max(len(lines), 2)
    y_top = max(0, h - bar_h)

    # Render crisp RGB bar ONCE (premultiplied by 0.78 opacity against dark bg)
    pil_bar = Image.new("RGB", (w, bar_h), (15, 15, 15))
    draw = ImageDraw.Draw(pil_bar)

    for ln, line in enumerate(lines):
        x = 12
        y = 8 + ln * row_h
        for disp, ok, bgr, tw in line:
            rgb = (bgr[2], bgr[1], bgr[0])
            if ok:
                draw.rectangle((x, y + 4, x + 16, y + 20), fill=rgb)
                draw.text((x + 22, y), disp, font=font, fill=(255, 255, 255))
            else:
                draw.rectangle((x, y + 4, x + 16, y + 20), outline=(120, 120, 120), width=1)
                draw.text((x + 22, y), disp, font=font, fill=(165, 165, 165))
                draw.line((x + 20, y + 13, x + 24 + tw, y + 13), fill=(165, 165, 165), width=1)
            x += 26 + tw + 18

    rx = max(w - right_margin + 10, 10)
    draw.text((rx, 10), str(state), font=font_state, fill=(255, 255, 0))
    status_line2 = f"FPS {fps_int}" + (f"  {extra_hint}" if extra_hint else "")
    draw.text((rx, 10 + row_h), status_line2, font=font_small, fill=(80, 255, 80))

    bgr_u8 = cv2.cvtColor(np.array(pil_bar, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    _BAR_CACHE["key"] = cache_key
    _BAR_CACHE["bgr_u8"] = bgr_u8
    _BAR_CACHE["bar_h"] = bar_h

    roi = frame[y_top:h, 0:w]
    cv2.addWeighted(roi, 0.22, bgr_u8, 1.0, 0.0, dst=roi)
