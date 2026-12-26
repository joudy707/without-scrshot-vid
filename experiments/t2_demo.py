"""T2 experiment: run grid detection on photos, save overlays/warps + CSV.
Usage:  python experiments/t2_demo.py data/photos/paper1  [more files/folders]
"""
import sys, os, glob, csv, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2
from ar_wordsearch.grid import detect_grid, draw_overlay

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "T2")

def collect(args):
    files = []
    for a in args:
        files += sorted(glob.glob(os.path.join(a, "*.[pj][np]g"))) if os.path.isdir(a) else [a]
    return files

def main():
    files = collect(sys.argv[1:])
    if not files:
        sys.exit(__doc__)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        r = detect_grid(img)
        base = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(RESULTS_DIR, f"t2_overlay_{base}.png"), draw_overlay(img, r))
        if r.found:
            cv2.imwrite(os.path.join(RESULTS_DIR, f"t2_warp_{base}.png"), r.warped)
        H = json.dumps(r.H.tolist(), separators=(",", ":")) if r.found else ""
        Hinv = json.dumps(r.Hinv.tolist(), separators=(",", ":")) if r.found else ""
        rows.append([base, r.found, r.rows, r.cols, round(r.score, 3), round(r.ms, 1), r.reason, H, Hinv])
        print(rows[-1])
    with open(os.path.join(RESULTS_DIR, "t2_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "found", "rows", "cols", "score", "ms", "reason", "H_image_to_grid", "Hinv_grid_to_image"])
        w.writerows(rows)

if __name__ == "__main__":
    main()
