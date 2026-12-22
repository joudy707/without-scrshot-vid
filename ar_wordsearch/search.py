"""T3 - word search (8 directions), tolerant search, orientation."""
import numpy as np

from .grid import DIRS8


def find_word(cands, word, max_sub=0, low=None):
    """Best straight-line match of `word`. Up to max_sub letters may come from the 2nd/3rd
    candidate, only in low-confidence cells (`low`). Returns the best match or None;
    match["all"] lists every position with the same number of substitutions."""
    rows, cols = len(cands), len(cands[0])
    matches = {}        # key = set of cells, so a palindrome is counted once
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRS8:
                er, ec = r + dr * (len(word) - 1), c + dc * (len(word) - 1)
                if not (0 <= er < rows and 0 <= ec < cols):
                    continue
                cells, subs, score = [], 0, 0.0
                for i, ch in enumerate(word):
                    rr, cc = r + dr * i, c + dc * i
                    opts = cands[rr][cc]
                    rank = next((k for k, (x, _) in enumerate(opts) if x == ch), None)
                    if rank is None or (rank > 0 and (low is None or (rr, cc) not in low)):
                        break
                    subs += rank > 0
                    if subs > max_sub:
                        break
                    cells.append((rr, cc))
                    score += opts[rank][1]
                else:
                    key = (-subs, score)
                    spot = frozenset(cells)
                    if spot not in matches or key > matches[spot]["key"]:
                        matches[spot] = dict(word=word, start=(r, c), dir=(dr, dc),
                                             cells=cells, doubt=subs > 0, key=key)
    if not matches:
        return None
    ranked = sorted(matches.values(), key=lambda m: m["key"], reverse=True)
    best = ranked[0]
    best["all"] = [m for m in ranked if m["key"][0] == best["key"][0]]
    return best


def low_cells(cands, frac=0.2):
    """Return a limited set of genuinely uncertain cells by score and candidate gap."""
    q = [(o[0][1] - o[1][1], (r, c))
         for r, row in enumerate(cands) for c, o in enumerate(row) if len(o) > 1]
    eligible = [(gap, p) for gap, p in q if gap <= 0.12 or
                next(o[0][1] for r, row in enumerate(cands) for c, o in enumerate(row)
                     if (r, c) == p) < 0.70]
    limit = max(1, int(len(q) * frac)) if q else 0
    return {p for _, p in sorted(eligible)[:limit]}


def search_all(cands, words):
    """{word: match or None}. Exact first, then 1-2 substitutions (words of 4+ letters)."""
    low = low_cells(cands)
    out = {}
    for w in words:
        m = find_word(cands, w)
        if m is None and len(w) >= 4:
            m = find_word(cands, w, max_sub=1 if len(w) < 6 else 2, low=low)
        out[w] = m
    return out


def solve(reader, warped, words, cell_px=48):
    """Try all four rotations; rank by exact words, total words, then confidence."""
    best = None
    for k in range(4):
        cands = reader.read_grid(np.ascontiguousarray(np.rot90(warped, k)), cell_px)
        found = search_all(cands, words)
        exact = sum(m is not None and not m["doubt"] for m in found.values())
        total = sum(m is not None for m in found.values())
        conf = float(np.mean([o[0][1] if o else 0 for row in cands for o in row]))
        key = (exact, total, conf)
        if best is None or key > best["key"]:
            best = dict(k=k, cands=cands, found=found, key=key)
    return best


def letters(cands):
    return ["".join(o[0][0] if o else "." for o in row) for row in cands]
