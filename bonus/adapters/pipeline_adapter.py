"""Isolated adapter subclassing `ar_wordsearch.pipeline.Pipeline`.

Why an adapter is needed:
- Core `Pipeline._job()` and `Pipeline._finish()` hardcode `from .search import search_all`.
- Bonus B2 needs `search_free_path_all` (Trie + Backtracking) and `neighbor_map`.
- Bonus B1 uses `ArabicLetterReader` and evaluates all 4 rotations with Arabic words.

Zero lines of `ar_wordsearch/` are modified.
"""
import time
import numpy as np

from ar_wordsearch.grid import DIRS8
from ar_wordsearch.pipeline import CELL, READS, Pipeline
from ar_wordsearch.reader import remove_background
from ar_wordsearch.search import search_all

from bonus.free_path import search_free_path_all


def _build_neighbor_map(rows, cols):
    return {
        (r, c): [(r + dr, c + dc) for dr, dc in DIRS8
                 if 0 <= r + dr < rows and 0 <= c + dc < cols]
        for r in range(rows) for c in range(cols)
    }


class BonusPipeline(Pipeline):
    """Extends core `Pipeline` with pluggable search engine (straight or free-path)
    and optional live-mode safety bounds for degenerate OCR noise."""

    def __init__(
        self,
        reader,
        words,
        use_free_path=False,
        live_max_paths_per_word=200,
        live_max_nodes=250_000,
    ):
        self.use_free_path = bool(use_free_path)
        self.live_max_paths_per_word = live_max_paths_per_word
        self.live_max_nodes = live_max_nodes
        self.search_stats = None
        super().__init__(reader, words)

    def reset(self):
        self.search_stats = None
        super().reset()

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
        """Override core `_job` solely to call `self._run_search` instead of hardcoded `search_all`."""
        best = None
        for k in ks:
            w = remove_background(np.ascontiguousarray(np.rot90(warped, k)))
            rows, cols = w.shape[0] // CELL, w.shape[1] // CELL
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
            if self.state == "TRACK":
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
        """Override core `_finish` solely to call `self._run_search` on voted candidates."""
        self.k, cands = self.result
        if self.state == "TRACK":
            self.since = 0
            safe = None
            mask = self._job_free if self._job_free is not None else self.free
            if mask is not None:
                safe = mask.reshape(self.size[0], 2, self.size[1], 2).all(axis=(1, 3))
                safe = np.rot90(safe, self.k)
            sure = [
                (o[0][0], self.matrix[r][c])
                for r, row in enumerate(cands)
                for c, o in enumerate(row)
                if o and o[0][1] > 0.75 and (safe is None or safe[r, c])
            ]
            diff = sum(a != b for a, b in sure) / max(1, len(sure))
            self.changed = self.changed + 1 if diff > 0.3 else 0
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
