"""T6 live app: same behavior as the main app, using the scratch algorithms."""
import argparse
import json
import os
import time

import cv2
import numpy as np

from ar_wordsearch.app import load_words, put_text
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.overlay import status_bar, word_color
from ar_wordsearch.search import search_all
from ar_wordsearch.timing import FPSCounter
from ar_wordsearch.video_source import VideoSource

from .homography import apply_homography, dlt_homography
from .reader import T6LetterReader
from .warp import warp_perspective

CELL = 24


def draw_words(shown, quad, rows, cols, found, words):
    W, H = cols * CELL, rows * CELL
    rect = np.float64([[0, 0], [W, 0], [W, H], [0, H]])
    Hinv = dlt_homography(rect, quad)
    layer = shown.copy()
    thick = 5
    for i, word in enumerate(words):
        m = found.get(word)
        if not m:
            continue
        color = word_color(i)
        for match in m.get("all", [m])[:3]:
            (r0, c0), (r1, c1) = match["cells"][0], match["cells"][-1]
            pts = np.float64([[(c0 + 0.5) * CELL, (r0 + 0.5) * CELL],
                              [(c1 + 0.5) * CELL, (r1 + 0.5) * CELL]])
            p = np.round(apply_homography(Hinv, pts)).astype(int)
            cv2.line(layer, tuple(p[0]), tuple(p[1]), color, thick, cv2.LINE_AA)
            cv2.circle(layer, tuple(p[0]), thick // 2, color, -1, cv2.LINE_AA)
            cv2.circle(layer, tuple(p[1]), thick // 2, color, -1, cv2.LINE_AA)
    return cv2.addWeighted(layer, 0.55, shown, 0.45, 0)


def json_found(found):
    """Copy search results into plain Python values for JSON.

    match['all'] contains the best match itself (so the overlay can draw every
    position), which makes the raw dict circular for json.dump. Keep the same
    information here without the self-reference.
    """
    def one(m, include_all=True):
        d = {
            "word": str(m["word"]),
            "start": [int(m["start"][0]), int(m["start"][1])],
            "dir": [int(m["dir"][0]), int(m["dir"][1])],
            "cells": [[int(r), int(c)] for r, c in m["cells"]],
            "doubt": bool(m["doubt"]),
            "key": [int(m["key"][0]), float(m["key"][1])],
        }
        if include_all:
            d["all"] = [one(x, include_all=False) for x in m.get("all", [m])]
        return d

    return {word: (None if m is None else one(m)) for word, m in found.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index, video file, or image folder")
    ap.add_argument("--words", default="data/words/words_10.txt")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--snap-dir", default="snapshots")
    args = ap.parse_args()

    words = load_words(args.words)
    print(f"Loaded {len(words)} words: {words}")
    src = VideoSource(args.source)
    reader = T6LetterReader()
    fps = FPSCounter()
    found, read_quad, read_size, res = {}, None, None, None
    paused, debug, frame, state = False, False, None, "SEARCH"
    detect_ms = read_ms = 0.0
    os.makedirs(args.snap_dir, exist_ok=True)
    os.makedirs("results/t6", exist_ok=True)

    print("T6 app. Keys: q/ESC quit | space pause | s snapshot | r reset | d debug")
    while True:
        if not paused:
            ok, frame = src.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            fps.tick()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            t0 = time.perf_counter()
            res = detect_grid(frame)
            detect_ms = (time.perf_counter() - t0) * 1000
            if res.found and res.score >= 0.85:
                size = (res.rows, res.cols)
                moved = read_quad is None or np.abs(res.quad - read_quad).max() > 35
                if read_quad is None or read_size != size or moved:
                    state = "READ"
                    t0 = time.perf_counter()
                    W, H = res.cols * CELL, res.rows * CELL
                    rect = np.float64([[0, 0], [W, 0], [W, H], [0, H]])
                    Hmat = dlt_homography(res.quad, rect)
                    warped = warp_perspective(gray, Hmat, (W, H))
                    cands = reader.read_grid(warped, CELL)
                    found = search_all(cands, words)
                    read_quad, read_size = res.quad.copy(), size
                    read_ms = (time.perf_counter() - t0) * 1000
                    matrix = [[o[0][0] if o else "." for o in row] for row in cands]
                    print("\n".join("".join(row) for row in matrix))
                    for w, m in found.items():
                        note = " (with doubt)" if m and m["doubt"] else ""
                        print(f"  {w}: " + (f"start={m['start']} dir={m['dir']}{note}" if m else "not found"))
                    with open("results/t6/t6_live.json", "w", encoding="utf-8") as fh:
                        json.dump({"rows": res.rows, "cols": res.cols, "cell_px": CELL,
                                   "matrix": matrix, "found": json_found(found),
                                   "read_ms": round(read_ms, 1)},
                                  fh, indent=2)
                state = "TRACK"
            else:
                state = "SEARCH"

        shown = frame.copy() if frame is not None else np.zeros((480, 640, 3), np.uint8)
        if state == "TRACK" and res is not None:
            shown = draw_words(shown, res.quad, res.rows, res.cols, found, words)
            if debug:
                cv2.polylines(shown, [res.quad.astype(np.int32)], True, (0, 255, 255), 2)
        lines = [f"FPS: {fps.fps:.1f}", f"STATE: {state}",
                 f"detect: {detect_ms:.0f} ms", f"read: {read_ms:.0f} ms"]
        for i, text in enumerate(lines):
            put_text(shown, text, (10, 25 + i * 24))
        status_bar(shown, words, found, state, fps.fps, put_text)
        cv2.imshow("T6 Scratch AR Word Search", shown)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            debug = not debug
        elif key == ord("r"):
            found, read_quad, read_size, state, res = {}, None, None, "SEARCH", None
        elif key == ord("s") and frame is not None:
            path = os.path.join(args.snap_dir, f"t6_snap_{int(time.time() * 1000)}.png")
            cv2.imwrite(path, frame)
            print("Saved", path)

    print(f"Median FPS: {fps.median_fps:.1f} (T6 scratch, target: >= 15 is not expected)")
    src.release()
    cv2.destroyAllWindows()
