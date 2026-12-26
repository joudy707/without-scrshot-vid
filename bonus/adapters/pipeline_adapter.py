"""Isolated adapter subclassing `ar_wordsearch.pipeline.Pipeline`.

Enhancements over core Pipeline (zero lines of `ar_wordsearch/` modified):
- Pluggable search engine (`search_free_path_all` for B2, `search_all` for B1 straight).
- Sparse cell sampling during `TRACK` paper-replacement checks (~10x faster than re-reading
  all 100-256 cells every 30 frames, eliminating FPS drops during steady tracking!).
- Stores `self.final_cands` for on-demand diagnostic capture (P09.1).
"""
import time
import numpy as np

from ar_wordsearch.grid import DIRS8
from ar_wordsearch.pipeline import CELL, READS, Pipeline
from ar_wordsearch.reader import remove_background
from ar_wordsearch.search import search_all

from bonus.free_path import search_free_path_all

TRACK_RECHECK_FRAMES = 45
MAX_SAMPLE_CELLS_TRACK = 20


def _build_neighbor_map(rows, cols):
    return {
        (r, c): [(r + dr, c + dc) for dr, dc in DIRS8
                 if 0 <= r + dr < rows and 0 <= c + dc < cols]
        for r in range(rows) for c in range(cols)
    }


def _sample_coords(rows, cols, max_samples=MAX_SAMPLE_CELLS_TRACK):
    """Deterministic evenly-spaced grid sample covering corners, edges, and interior."""
    total = rows * cols
    if total <= max_samples:
        return [(r, c) for r in range(rows) for c in range(cols)]
    n_r = max(2, min(rows, int(round(np.sqrt(max_samples * rows / max(1, cols))))))
    n_c = max(2, min(cols, max(1, max_samples // n_r)))
    rs = sorted(set(np.linspace(0, rows - 1, n_r).round().astype(int).tolist()))
    cs = sorted(set(np.linspace(0, cols - 1, n_c).round().astype(int).tolist()))
    return [(r, c) for r in rs for c in cs]


class BonusPipeline(Pipeline):
    """Extends core `Pipeline` with pluggable search engine, sparse TRACK replacement
    checking, and diagnostic candidate retention."""

    def __init__(
        self,
        reader,
        words,
        use_free_path=False,
        live_max_paths_per_word=200,
        live_max_nodes=250_000,
        track_recheck_frames=TRACK_RECHECK_FRAMES,
        sparse_track_recheck=True,
    ):
        self.use_free_path = bool(use_free_path)
        self.live_max_paths_per_word = live_max_paths_per_word
        self.live_max_nodes = live_max_nodes
        self.track_recheck_frames = int(track_recheck_frames)
        self.sparse_track_recheck = bool(sparse_track_recheck)
        self.search_stats = None
        self.final_cands = None
        self._is_sparse_job = False
        super().__init__(reader, words)

    def reset(self):
        self.search_stats = None
        self.final_cands = None
        self._is_sparse_job = False
        super().reset()

    def process(self, frame):
        # Adjust core RECHECK cadence cleanly without modifying pipeline.py
        if self.state == "TRACK" and self.job is None and self.since < self.track_recheck_frames:
            saved_since = self.since
            super().process(frame)
            # Prevent parent's hardcoded RECHECK=30 from starting a premature job
            if saved_since >= 29 and self.since < self.track_recheck_frames and self.job is not None:
                self.job = None
            return
        super().process(frame)

    def _run_search(self, cands):
        rows = len(cands)
        cols = len(cands[0]) if rows else 0
        if self.use_free_path:
            nmap = _build_neighbor_map(rows, cols)
            found, stats = search_free_path_all(
                cands,
                self.words,
                neighbor_map=nmap,
                tolerant=True,
                max_paths_per_word=self.live_max_paths_per_word,
                max_nodes=self.live_max_nodes,
                return_meta=True,
            )
            self.search_stats = stats
            return found
        return search_all(cands, self.words)

    def _job(self, warped, ks):
        """Read grid cells; during TRACK replacement checks, sample evenly spaced cells
        (~10x faster) instead of re-reading all 100-256 cells."""
        best = None
        in_track = (self.state == "TRACK")
        self._is_sparse_job = in_track and self.sparse_track_recheck

        for k in ks:
            w = remove_background(np.ascontiguousarray(np.rot90(warped, k)))
            rows, cols = w.shape[0] // CELL, w.shape[1] // CELL
            if self._is_sparse_job:
                coords = _sample_coords(rows, cols, MAX_SAMPLE_CELLS_TRACK)
                sampled = {}
                for r, c in coords:
                    start = time.perf_counter()
                    sampled[(r, c)] = self.reader.read_cell(
                        w[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
                    )
                    self.stage_ms["read"] += (time.perf_counter() - start) * 1000.0
                    if time.perf_counter() > self.deadline:
                        yield
                conf = float(np.mean([o[0][1] if o else 0.0 for o in sampled.values()]))
                best = (conf, k, sampled)
                continue

            cands = [[None] * cols for _ in range(rows)]
            for r in range(rows):
                for c in range(cols):
                    start = time.perf_counter()
                    cands[r][c] = self.reader.read_cell(
                        w[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
                    )
                    self.stage_ms["read"] += (time.perf_counter() - start) * 1000.0
                    if time.perf_counter() > self.deadline:
                        yield
            conf = float(np.mean([o[0][1] if o else 0.0 for row in cands for o in row]))
            if in_track:
                if best is None or conf > best[0]:
                    best = (conf, k, cands)
                continue
            found = self._measure("search", self._run_search, cands)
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
                safe = mask.reshape(self.size[0], 2, self.size[1], 2).all(axis=(1, 3))
                safe = np.rot90(safe, self.k)
            if isinstance(cands, dict):
                sure = [
                    (o[0][0], self.matrix[r][c])
                    for (r, c), o in cands.items()
                    if o and o[0][1] > 0.72 and (safe is None or safe[r, c])
                ]
            else:
                sure = [
                    (o[0][0], self.matrix[r][c])
                    for r, row in enumerate(cands)
                    for c, o in enumerate(row)
                    if o and o[0][1] > 0.72 and (safe is None or safe[r, c])
                ]
            if len(sure) >= 4:
                diff = sum(a != b for a, b in sure) / float(len(sure))
                self.changed = self.changed + 1 if diff > 0.35 else 0
                if self.changed >= 2:
                    self.reset()
            return

        if self.votes is None:
            self.votes = [[{} for _ in row] for row in cands]
        for r, row in enumerate(cands):
            for c, options in enumerate(row):
                for letter, conf in options:
                    self.votes[r][c][letter] = self.votes[r][c].get(letter, 0.0) + conf
        self.reads += 1
        if self.reads < READS:
            return
        final = [
            [
                sorted(((x, s / READS) for x, s in v.items()), key=lambda t: -t[1])[:3]
                for v in row
            ]
            for row in self.votes
        ]
        self.final_cands = final
        self.matrix = [[o[0][0] if o else "." for o in row] for row in final]
        self.found = self._measure("search", self._run_search, final)
        if not any(self.found.values()):
            self.k, self.votes, self.reads = None, None, 0
            self.fails += 1
            if self.fails >= 2:
                self.reset()
            return
        self.ref_warp = self.job_warp
        self.state, self.since = "TRACK", 0
