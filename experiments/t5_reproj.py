"""Reprojection error at the grid corners:
python experiments/t5_reproj.py video.mp4 words.txt
Every 10th frame we run the full grid detection and compare its corners with the tracked ones."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.video_source import VideoSource

words = [w.strip().upper() for w in open(sys.argv[2]) if w.strip()]
pipe, src, errors, i = Pipeline(LetterReader(), words), VideoSource(sys.argv[1]), [], 0
while True:
    ok, frame = src.read()
    if not ok:
        break
    pipe.process(frame)
    if pipe.state == "TRACK" and not pipe.tracker.misses and i % 10 == 0:
        ref = detect_grid(frame)
        if ref.found and ref.score >= 0.9 and (ref.rows, ref.cols) == pipe.size:
            # the corner order may start from another corner: take the best of the 4 shifts
            errors.append(min(np.linalg.norm(np.roll(ref.quad, s, 0) - pipe.quad, axis=1).mean()
                              for s in range(4)))
    i += 1
if errors:
    out = {"compared_frames": len(errors), "mean_px": round(float(np.mean(errors)), 2),
           "median_px": round(float(np.median(errors)), 2), "max_px": round(float(np.max(errors)), 2)}
else:
    out = {"compared_frames": 0}
print(json.dumps(out, indent=2))
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/t5_reproj.json", "w"), indent=2)
