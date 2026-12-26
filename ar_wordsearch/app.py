"""Main loop (T1). Run: python -m ar_wordsearch --source 0 --words data/words/words_10.txt"""
import argparse
import os
import time

import cv2
import numpy as np

from .overlay import Overlay, status_bar
from .pipeline import Pipeline
from .reader import LetterReader
from .timing import FPSCounter, StageTimer
from .video_source import VideoSource


def load_words(path):
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return [w.strip().upper() for w in f if w.strip()]


def put_text(img, text, org, color=(0, 255, 0), scale=0.6):
    """Text with a black outline. Outline and text use the SAME thickness so they
    stay aligned (a thicker outline can drift away from the text)."""
    x, y = org
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX,
                            scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_hud(frame, fps, timer, pipeline_ms, paused):
    lines = [f"FPS: {fps:.1f}"] + [f"{k}: {v:.1f} ms" for k, v in timer.ms.items()]
    lines += [f"{k}: {v:.1f} ms" for k, v in pipeline_ms.items()]
    if paused:
        lines.append("PAUSED")
    for i, text in enumerate(lines):
        put_text(frame, text, (10, 25 + i * 22))
    return 25 + len(lines) * 22          # next free line, so debug text does not overlap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index, video file, or image folder")
    ap.add_argument("--words", default=None, help="text file, one word per line")
    ap.add_argument("--mirror", action="store_true", help="flip image (webcams)")
    ap.add_argument("--snap-dir", default="snapshots")
    args = ap.parse_args()

    words = load_words(args.words)
    print(f"Loaded {len(words)} words: {words}")

    src = VideoSource(args.source)
    timer, fps = StageTimer(), FPSCounter()
    pipe = Pipeline(LetterReader(), words)
    overlay, debug = Overlay(), False
    paused, frame, printed = False, None, None
    os.makedirs(args.snap_dir, exist_ok=True)

    print("Keys: q/ESC quit | space pause | s snapshot | r reset | d debug")
    while True:
        if not paused:
            with timer.stage("capture"):
                ok, frame = src.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            with timer.stage("pipeline"):
                pipe.process(frame)
            fps.tick()

        shown = frame.copy()
        free = None
        if pipe.state == "TRACK":
            with timer.stage("occlusion"):
                free = pipe.free_cells()
            with timer.stage("overlay"):
                overlay.build(pipe.found, words, *pipe.size, pipe.k)
                overlay.render(shown, pipe.draw_quad, free)
        next_y = draw_hud(shown, fps.fps, timer, pipe.stage_ms, paused)
        if debug:
            if pipe.quad is not None:
                color = (0, 255, 255) if pipe.tracker.misses else (0, 255, 0)
                cv2.polylines(shown, [pipe.quad.astype(np.int32)], True, color, 2)
            put_text(shown, f"STATE: {pipe.status()}", (10, next_y), scale=0.8)
            if free is not None:
                put_text(shown, f"match {pipe.align:.2f}  hidden cells {pipe.hidden_cells}  "
                                f"still {pipe.still}  misses {pipe.tracker.misses}",
                         (10, next_y + 22), scale=0.6)
        status_bar(shown, words, pipe.found, pipe.status(), fps.fps, put_text)
        cv2.imshow("AR Word Search", shown)

        if pipe.state == "TRACK" and pipe.matrix != printed:
            printed = pipe.matrix
            print("\n".join("".join(row) for row in printed))
            for w, m in pipe.found.items():
                note = " (with doubt)" if m and m["doubt"] else ""
                print(f"  {w}: " + (f"start={m['start']} dir={m['dir']}{note}" if m else "not found"))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            debug = not debug
        elif key == ord("r"):
            pipe.reset()
            printed = None
        elif key == ord("s") and frame is not None:
            path = os.path.join(args.snap_dir, f"snap_{int(time.time() * 1000)}.png")
            cv2.imwrite(path, frame)
            print("Saved", path)

    print(f"Median FPS: {fps.median_fps:.1f} (target: >= 15)")
    src.release()
    cv2.destroyAllWindows()
