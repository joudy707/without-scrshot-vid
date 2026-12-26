"""T4 measurements on a video (or camera): python experiments/t4_measure.py video.mp4 data/words/words_10.txt
Prints the percentage of frames that ran the full grid detection, the states and the speed."""
import collections
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch import pipeline as pl
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.video_source import VideoSource

source = sys.argv[1]
words = [w.strip().upper() for w in open(sys.argv[2]) if w.strip()]
calls = [0]
real_detect = pl.detect_grid


def counted(frame):
    calls[0] += 1
    return real_detect(frame)


pl.detect_grid = counted
pipe, src = pl.Pipeline(LetterReader(), words), VideoSource(source)
states, ms, detect_frames, n = collections.Counter(), [], 0, 0
while True:
    ok, frame = src.read()
    if not ok:
        break
    before = calls[0]
    t = time.perf_counter()
    pipe.process(frame)
    ms.append((time.perf_counter() - t) * 1000)
    detect_frames += calls[0] > before
    states[pipe.state] += 1
    n += 1
tracked = states["READ"] + states["TRACK"]
out = {"frames": n,
       "full_detection_percent": round(100 * detect_frames / n, 1),
       "frames_with_grid_percent": round(100 * tracked / n, 1),
       "states_percent": {k: round(100 * v / n, 1) for k, v in states.items()},
       "median_ms_per_frame": round(float(np.median(ms)), 1),
       "median_fps": round(1000 / float(np.median(ms)), 1)}
print(json.dumps(out, indent=2))
out_dir = os.path.join(os.path.dirname(__file__), "..", "results", "T4")
os.makedirs(out_dir, exist_ok=True)
json.dump(out, open(os.path.join(out_dir, "t4_measure.json"), "w"), indent=2)
