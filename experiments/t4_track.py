"""Try the tracker: python experiments/t4_track.py 0   (or a video file)"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.tracker import Tracker
from ar_wordsearch.video_source import VideoSource

src = VideoSource(sys.argv[1] if len(sys.argv) > 1 else "0")
tracker, times, detections, last = Tracker(), [], 0, None
while True:
    ok, frame = src.read()
    if not ok:
        break
    t = time.perf_counter()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    quad = tracker.update(gray)
    if quad is None:                      # lost: run the full detection
        detections += 1
        res = detect_grid(frame)
        if res.found and res.score >= 0.9:
            # LOCK: two good detections in a row must agree before we trust the box
            if last is not None and np.abs(res.quad - last).max() < 25 and tracker.start(gray, res.quad):
                quad = tracker.quad
            last = res.quad
        else:
            last = None
    times.append(time.perf_counter() - t)
    if quad is not None:
        cv2.polylines(frame, [quad.astype(np.int32)], True, (0, 255, 255) if tracker.misses else (0, 255, 0), 2)
    cv2.imshow("T4 tracker", frame)
    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break
if times:
    print(f"frames {len(times)}, full detections {detections}, "
          f"median {1000 * np.median(times):.1f} ms")