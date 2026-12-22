"""python experiments/t3_eval.py results/t2_warp_*.png   (compares with experiments/truth.txt)"""
import glob, os, sys, time
from collections import Counter
import cv2

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.search import letters, solve

truth = open(os.path.join(ROOT, "experiments", "Truth", "truth.txt")).read().split()
words = [w.strip().upper() for w in open(os.path.join(ROOT, "words3.txt")) if w.strip()]
files = [f for a in sys.argv[1:] for f in sorted(glob.glob(a))]

for holes in (False, True):
    reader, confusion, ok, n = LetterReader(use_holes=holes), Counter(), 0, 0
    print(f"\n=== hole feature: {holes}")
    for f in files:
        t = time.perf_counter()
        res = solve(reader, cv2.imread(f, 0), words)
        ms = (time.perf_counter() - t) * 1000
        bad = 0
        for a, b in zip(truth, letters(res["cands"])):
            for x, y in zip(a, b):
                n += 1
                ok += x == y
                if x != y:
                    confusion[(x, y)] += 1
                    bad += 1
        found = {w: ("?" if m["doubt"] else "ok") for w, m in res["found"].items() if m}
        print(f"{os.path.basename(f)[-26:]}: rot={res['k']} errors={bad} {ms:.0f}ms {found}")
    print(f"accuracy {ok}/{n} = {ok / n:.1%}")
    print("top confusions (true, read):", confusion.most_common(8))
