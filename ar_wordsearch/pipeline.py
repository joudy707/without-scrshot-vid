"""T4 - five states: SEARCH -> LOCK -> READ -> TRACK -> LOST."""
import time

import cv2
import numpy as np

from .grid import detect_grid
from .reader import remove_background
from .search import search_all
from .tracker import Tracker

CELL, READS, RECHECK = 48, 3, 30
SUB = 2             # occlusion is checked on SUB x SUB blocks per cell (finer than whole cells)
SLICE = 0.03        # seconds of letter reading per frame, so the video never freezes


class Pipeline:
    def __init__(self, reader, words):
        self.reader, self.words = reader, words
        self.reset()

    def reset(self):
        self.state, self.tracker = "SEARCH", Tracker()
        self.quad = self.last = None
        self.size, self.k, self.votes, self.reads = None, None, None, 0
        self.matrix, self.found = None, {}
        self.best_sharp, self.since, self.changed = 0.0, 0, 0
        self.job, self.result, self.skip = None, None, 0
        self._job_free = None
        self.ref_warp = self.job_warp = self.draw_quad = self.free = None
        self.hidden_cells = 0
        self.fails, self.align, self.checks, self.bad, self.cool = 0, 1.0, 0, 0, 0
        self.cov, self.still = None, True
        self.stage_ms = {"detect": 0.0, "read": 0.0, "search": 0.0, "track": 0.0}
        self._frame_serial = 0
        self._mask_serial = None
        self._mask_reference_source = self._mask_reference = None

    def _measure(self, name, fn, *args):
        start = time.perf_counter()
        try:
            return fn(*args)
        finally:
            self.stage_ms[name] = (time.perf_counter() - start) * 1000

    def process(self, frame):
        self._frame_serial += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for name in self.stage_ms:
            self.stage_ms[name] = 0.0
        if self.state == "LOST":
            self.reset()
        if self.state in ("SEARCH", "LOCK"):
            self._find(frame, gray)
            return
        before = self.quad
        self.quad = self._measure("track", self.tracker.update, gray)
        if self.quad is None:
            self.state = "LOST"
            return
        still = np.abs(self.quad - before).max() < 4
        self.gray, self.still = gray, still
        if self.state == "TRACK" and self.ref_warp is not None:
            self.free_cells()  # compute once, shared by replacement checking and rendering
        # smooth the corners we draw with (a jump of more than 40 px is a real move: follow it)
        if self.draw_quad is None or np.abs(self.quad - self.draw_quad).max() > 40:
            self.draw_quad = self.quad.copy()
        else:
            self.draw_quad = 0.85 * self.quad + 0.15 * self.draw_quad
        self.since += 1
        if self.state == "TRACK" and self.ref_warp is not None:
            self._check_alignment(frame, gray, still)
        if self.job is not None:                            # continue reading letters
            self.deadline = time.perf_counter() + SLICE
            try:
                next(self.job)
            except StopIteration:
                self.job = None
                self._finish()
            return
        due = self.state == "READ" or self.since >= RECHECK
        if due and still and not self.tracker.misses and self._sharp(gray):
            ks = range(4) if self.k is None else [self.k]
            self.job_warp = self._warp(gray)
            self._job_free = self.free.copy() if self.state == "TRACK" and self.free is not None else None
            self.job = self._job(self.job_warp, ks)

    def _find(self, frame, gray):
        self.skip = (self.skip + 1) % 2                     # full detection on every 2nd frame
        if self.skip and self.state == "SEARCH":
            return
        res = self._measure("detect", detect_grid, frame)
        if not (res.found and res.score >= 0.9):
            self.state, self.last = "SEARCH", None
            return
        agrees = (self.last is not None and (res.rows, res.cols) == self.last[1]
                  and np.abs(res.quad - self.last[0]).max() < 30)
        self.last = (res.quad, (res.rows, res.cols))
        self.state = "LOCK"
        if agrees and self.tracker.start(gray, res.quad):
            self.quad, self.size, self.state = self.tracker.quad, (res.rows, res.cols), "READ"

    def status(self):
        """Short text for the screen, so we can see what the system is doing."""
        if self.state == "SEARCH":
            return "NO GRID"
        if self.state == "READ":
            return f"READ {self.reads}/{READS}" + ("  (reading...)" if self.job else "  (hold still)")
        return self.state

    def _warp(self, gray, quad=None):
        rows, cols = self.size
        w, h = cols * CELL, rows * CELL
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        H = cv2.getPerspectiveTransform(np.float32(self.quad if quad is None else quad), dst)
        return cv2.warpPerspective(gray, H, (w, h))

    def _sharp(self, gray):
        """Variance of the Laplacian; skip frames much blurrier than the best one."""
        value = cv2.Laplacian(self._warp(gray), cv2.CV_64F).var()
        self.best_sharp = max(value, 0.98 * self.best_sharp)
        return value >= 0.6 * self.best_sharp

    def _job(self, warped, ks):
        """Read the grid a little at a time (a generator: it pauses when the frame's time is
        used up). With several rotations, keep the one that finds the most words."""
        best = None
        for k in ks:
            w = remove_background(np.ascontiguousarray(np.rot90(warped, k)))
            rows, cols = w.shape[0] // CELL, w.shape[1] // CELL
            cands = [[None] * cols for _ in range(rows)]
            for r in range(rows):
                for c in range(cols):
                    start = time.perf_counter()
                    cands[r][c] = self.reader.read_cell(
                        w[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL])
                    self.stage_ms["read"] += (time.perf_counter() - start) * 1000
                    if time.perf_counter() > self.deadline:
                        yield
            conf = float(np.mean([o[0][1] if o else 0 for row in cands for o in row]))
            if self.state == "TRACK":
                # Tracking reads only to detect paper replacement. Search runs
                # during initial recognition and again after a replacement.
                if best is None or conf > best[0]:
                    best = (conf, k, cands)
                continue
            found = self._measure("search", search_all, cands, self.words)
            exact = sum(m is not None and not m["doubt"] for m in found.values())
            total = sum(m is not None for m in found.values())
            if best is None or (exact, total, conf) > best[0]:
                best = ((exact, total, conf), k, cands)
        self.result = best[1:]

    def _finish(self):
        self.k, cands = self.result
        if self.state == "TRACK":
            self.since = 0
            safe = None
            mask = self._job_free if self._job_free is not None else self.free
            if mask is not None:
                # Mask is in the physical warp orientation; OCR candidates follow self.k.
                safe = mask.reshape(self.size[0], SUB, self.size[1], SUB).all(axis=(1, 3))
                safe = np.rot90(safe, self.k)
            sure = [(o[0][0], self.matrix[r][c]) for r, row in enumerate(cands)
                    for c, o in enumerate(row) if o and o[0][1] > 0.75
                    and (safe is None or safe[r, c])]
            diff = sum(a != b for a, b in sure) / max(1, len(sure))
            self.changed = self.changed + 1 if diff > 0.3 else 0
            if self.changed >= 2:                           # another paper
                self.reset()
            return
        if self.votes is None:
            self.votes = [[{} for _ in row] for row in cands]
        for r, row in enumerate(cands):
            for c, options in enumerate(row):
                for letter, conf in options:
                    self.votes[r][c][letter] = self.votes[r][c].get(letter, 0) + conf
        self.reads += 1
        if self.reads < READS:
            return
        final = [[sorted(((x, s / READS) for x, s in v.items()), key=lambda t: -t[1])[:3]
                  for v in row] for row in self.votes]
        self.matrix = [[o[0][0] if o else "." for o in row] for row in final]
        self.found = search_all(final, self.words)
        if not any(self.found.values()):                    # bad rotation or bad reads: retry
            self.k, self.votes, self.reads = None, None, 0
            self.fails += 1
            if self.fails >= 2:                             # maybe the grid we locked is wrong
                self.reset()
            return
        self.ref_warp = self.job_warp                       # clean view, to find hands later
        self.state, self.since = "TRACK", 0

    def _ncc(self, gray, quad=None):
        """Per-cell normalized correlation between the grid seen now and the clean view from READ."""
        rows, cols = self.size
        n = 16
        cur = cv2.resize(self._warp(gray, quad), (cols * n, rows * n), interpolation=cv2.INTER_AREA)
        ref = cv2.resize(self.ref_warp, (cols * n, rows * n), interpolation=cv2.INTER_AREA)
        cur, ref = cv2.GaussianBlur(cur, (3, 3), 0), cv2.GaussianBlur(ref, (3, 3), 0)   # forgive 1-2 px shifts

        def cells(img):
            return img.astype(np.float32).reshape(rows, n, cols, n).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
        a, b = cells(cur), cells(ref)
        a, b = a - a.mean(2, keepdims=True), b - b.mean(2, keepdims=True)
        ncc = (a * b).sum(2) / (np.sqrt((a * a).sum(2) * (b * b).sum(2)) + 1e-6)
        return ncc, b.std(2) > 4                             # blank cells cannot be compared

    def _alignment(self, gray, quad=None):
        ncc, textured = self._ncc(gray, quad)
        return float(np.median(ncc[textured])) if textured.any() else 1.0

    def _check_alignment(self, frame, gray, still):
        """If the grid we track no longer matches the clean view, look for the grid again and
        move the tracker to it. A hand only spoils some cells; a shifted box spoils all of them."""
        self.cool = max(0, self.cool - 1)
        self.checks += 1
        if self.checks % 5 or not still or self.tracker.misses or not self._sharp_now():
            return
        self.align = self._alignment(gray)
        self.bad = self.bad + 1 if self.align < 0.3 else 0
        if self.align >= 0.55 or self.cool:
            return
        self.cool = 10
        res = detect_grid(frame)
        if res.found and res.score >= 0.9 and (res.rows, res.cols) == self.size:
            shifts = [np.roll(res.quad, s, 0) for s in range(4)]  # same corner order as the tracker
            quad = min(shifts, key=lambda q: np.linalg.norm(q - self.quad, axis=1).sum())
            better = self._alignment(gray, quad)
            if better > self.align + 0.15 and better > 0.6 and self.tracker.start(gray, quad):
                self.quad, self.draw_quad, self.align, self.bad = self.tracker.quad, quad.copy(), better, 0
                return
        if self.bad >= 4:                                   # nothing matches any more: another paper
            self.state = "LOST"

    def _occlusion_ncc(self):
        """Compare the current grid with the clean reference, both on SUB x SUB blocks per
        cell and on whole cells. Returns (ncc, textured, cell_ncc, cell_textured)."""
        rows, cols = self.size
        n = 16                                  # pixels per cell before splitting into blocks
        bs = n // SUB
        # Compare structure after the same background correction on both images. Raw
        # intensity edges from a cast shadow should not be classified as missing letters.
        cur = cv2.resize(remove_background(self._warp(self.gray)), (cols * n, rows * n),
                         interpolation=cv2.INTER_AREA)
        if self._mask_reference_source is not self.ref_warp:
            self._mask_reference_source = self.ref_warp
            self._mask_reference = cv2.resize(remove_background(self.ref_warp),
                                              (cols * n, rows * n), interpolation=cv2.INTER_AREA)
        ref = self._mask_reference
        cur, ref = cv2.GaussianBlur(cur, (5, 5), 0), cv2.GaussianBlur(ref, (5, 5), 0)

        def scores(a, b):
            textured = b.std(-1) > 4
            a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
            ncc = (a * b).sum(-1) / (np.sqrt((a * a).sum(-1) * (b * b).sum(-1)) + 1e-6)
            return ncc, textured

        def blocks(img):
            return (img.astype(np.float32)
                    .reshape(rows, SUB, bs, cols, SUB, bs)
                    .transpose(0, 3, 1, 4, 2, 5)
                    .reshape(rows, cols, SUB, SUB, bs * bs))

        def cells(img):
            return (img.astype(np.float32)
                    .reshape(rows, n, cols, n)
                    .transpose(0, 2, 1, 3)
                    .reshape(rows, cols, n * n))

        ncc, textured = scores(blocks(cur), blocks(ref))
        cell_ncc, cell_textured = scores(cells(cur), cells(ref))
        return ncc, textured, cell_ncc, cell_textured

    def free_cells(self):
        """Mask of the warped grid that is safe to draw on: False where a hand/finger covers
        the paper. It is rows*SUB x cols*SUB so the hidden area follows the hand instead of
        erasing whole cells. A moving or blurry paper makes everything look different, so the
        threshold is stricter then."""
        rows, cols = self.size
        if self._frame_serial and self._mask_serial == (self._frame_serial, id(self.ref_warp)):
            return self.free
        self._mask_serial = (self._frame_serial, id(self.ref_warp))
        if self.ref_warp is None:
            self.free = np.ones((rows * SUB, cols * SUB), bool)
            self.hidden_cells = 0
            return self.free
        ncc, textured, cell_ncc, cell_textured = self._occlusion_ncc()
        if cell_textured.any() and np.median(cell_ncc[cell_textured]) < 0.5:   # box not on the grid: cannot tell
            self.free = np.ones((rows * SUB, cols * SUB), bool)
            self.hidden_cells = 0
            return self.free
        steady = self.still and self._sharp_now()
        thr = 0.45 if steady else 0.2
        covered = textured & (ncc < thr)
        # If a whole cell no longer matches, hide all of it: this also covers blank parts of
        # the cell that cannot be compared block by block, so a line cannot peek through a hand.
        covered_cell = cell_textured & (cell_ncc < thr)
        covered = covered | covered_cell[:, :, None, None]
        grid = covered.transpose(0, 2, 1, 3).reshape(rows * SUB, cols * SUB).astype(np.uint8)
        # Bridge isolated sub-cell gaps, including low-texture portions of a covered letter.
        # Kernel spans one neighbouring sample in each direction (half a cell per sample).
        grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        covered = grid.reshape(rows, SUB, cols, SUB).transpose(0, 2, 1, 3).astype(bool)
        if self.cov is None or self.cov.shape != covered.shape:
            self.cov = np.zeros(covered.shape, int)
        self.cov = np.where(covered, np.minimum(self.cov + 1, 2), 0)
        free = self.cov < 2
        grid = free.transpose(0, 2, 1, 3).reshape(rows * SUB, cols * SUB)
        # Persistent regions can lie wholly inside the grid (pen or fingertip).
        count, labels, stats, _ = cv2.connectedComponentsWithStats((~grid).astype(np.uint8), connectivity=8)
        keep = np.zeros(count, bool)
        for i in range(1, count):
            area = stats[i, cv2.CC_STAT_AREA]
            keep[i] = area >= 4
        self.free = ~keep[labels]
        self.hidden_cells = int(((~self.free).reshape(rows, SUB, cols, SUB).mean(axis=(1, 3)) > 0.5).sum())
        return self.free

    def _sharp_now(self):
        value = cv2.Laplacian(self._warp(self.gray), cv2.CV_64F).var()
        return value >= 0.6 * self.best_sharp
