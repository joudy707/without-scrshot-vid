"""Bonus B2: Free-path (Wasla-style) word search engine.

Classical algorithms only:
- 8-neighbor graph traversal (reuses DIRS8 / neighbor_map from ar_wordsearch.grid)
- Prefix Trie for early branch pruning
- Backtracking DFS with O(1) flat visited tracking (never reuses a cell)
- Exhaustive path enumeration by default, or explicit bounded mode with truncation flags
- Optional tolerant fallback reusing ar_wordsearch.search.low_cells
"""
from dataclasses import dataclass, field
import time

from ar_wordsearch.grid import DIRS8
from ar_wordsearch.search import low_cells

from .trie import Trie


@dataclass
class SearchStats:
    elapsed_ms: float = 0.0
    nodes_visited: int = 0
    exact_words_found: int = 0
    tolerant_words_found: int = 0
    total_paths_found: int = 0
    truncated_words: list = field(default_factory=list)
    node_limit_hit: bool = False
    mode: str = "exhaustive"


def _build_flat_neighbors(rows, cols, neighbor_map=None):
    """Precompute flat neighbor index lists for O(1) adjacency lookup in DFS.

    Compatible with GridResult.neighbor_map() dict {(r, c): [(r2, c2), ...]}.
    """
    n = rows * cols
    adj = [[] for _ in range(n)]
    if neighbor_map is not None:
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                idx = base + c
                nbs = neighbor_map.get((r, c), ())
                # Sort deterministically for reproducible traversal order
                adj[idx] = [r2 * cols + c2 for r2, c2 in sorted(nbs)
                            if 0 <= r2 < rows and 0 <= c2 < cols]
    else:
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                idx = base + c
                out = []
                for dr, dc in DIRS8:
                    r2, c2 = r + dr, c + dc
                    if 0 <= r2 < rows and 0 <= c2 < cols:
                        out.append(r2 * cols + c2)
                adj[idx] = out
    return adj


def _make_path_record(word, cells_flat, cols, score, subs):
    cells = [(idx // cols, idx % cols) for idx in cells_flat]
    if len(cells) >= 2:
        first_dir = (cells[1][0] - cells[0][0], cells[1][1] - cells[0][1])
    else:
        first_dir = (0, 0)
    return {
        "word": word,
        "start": cells[0],
        "end": cells[-1],
        "dir": first_dir,
        "cells": cells,
        "doubt": subs > 0,
        "score": float(score),
        "key": (-subs, float(score)),
    }


def _pack_word_result(word, records, truncated=False, mode="exhaustive"):
    if not records:
        return None
    # Deterministic ordering: fewest substitutions, highest total confidence,
    # then lexicographical cell sequence.
    records.sort(key=lambda m: (m["key"][0], m["key"][1], tuple(-x for p in m["cells"] for x in p)),
                 reverse=True)
    best = dict(records[0])
    best["all"] = records
    best["path_count"] = len(records)
    best["truncated"] = bool(truncated)
    best["mode"] = mode
    return best


def find_free_paths_exact(
    cands,
    words,
    neighbor_map=None,
    max_paths_per_word=None,
    max_nodes=None,
    dedup_reversed_palindromes=False,
):
    """Multi-word exact free-path search using Trie + Backtracking.

    Returns (results_dict, stats) where results_dict maps each word to its
    packed match dictionary (or None if absent).
    """
    t0 = time.perf_counter()
    unique_words = list(dict.fromkeys(w for w in words if w))
    results = {w: None for w in unique_words}
    stats = SearchStats(mode="bounded" if (max_paths_per_word is not None or max_nodes is not None) else "exhaustive")

    if not cands or not cands[0] or not unique_words:
        stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, stats

    rows = len(cands)
    cols = len(cands[0])
    n = rows * cols
    adj = _build_flat_neighbors(rows, cols, neighbor_map)

    # Flatten top-1 letter and confidence for fast access in the hot DFS loop
    top_ch = [""] * n
    top_cf = [0.0] * n
    for r in range(rows):
        base = r * cols
        row = cands[r]
        for c in range(cols):
            opts = row[c]
            if opts:
                top_ch[base + c] = opts[0][0]
                top_cf[base + c] = float(opts[0][1])

    trie = Trie(unique_words)
    root_children = trie.root.children
    found_by_word = {w: [] for w in unique_words}
    seen_pal = {w: set() for w in unique_words} if dedup_reversed_palindromes else None
    truncated = set()
    visited = bytearray(n)
    path_buf = []
    nodes_visited = 0
    node_limit_hit = False

    def dfs(u, node, score):
        nonlocal nodes_visited, node_limit_hit
        nodes_visited += 1
        if max_nodes is not None and nodes_visited > max_nodes:
            node_limit_hit = True
            return

        w = node.word
        if w is not None:
            lst = found_by_word[w]
            if max_paths_per_word is not None and len(lst) >= max_paths_per_word:
                truncated.add(w)
            else:
                if seen_pal is not None:
                    key = frozenset(path_buf)
                    # Only deduplicate exact reversed identical paths
                    fwd = tuple(path_buf)
                    rev = fwd[::-1]
                    if fwd == rev or rev not in seen_pal[w]:
                        seen_pal[w].add(fwd)
                        lst.append(_make_path_record(w, path_buf, cols, score, subs=0))
                else:
                    lst.append(_make_path_record(w, path_buf, cols, score, subs=0))

        children = node.children
        if not children:
            return

        for v in adj[u]:
            if visited[v]:
                continue
            ch = top_ch[v]
            nxt = children.get(ch)
            if nxt is None:
                continue
            visited[v] = 1
            path_buf.append(v)
            dfs(v, nxt, score + top_cf[v])
            path_buf.pop()
            visited[v] = 0
            if node_limit_hit:
                return

    for start in range(n):
        nxt = root_children.get(top_ch[start])
        if nxt is None:
            continue
        visited[start] = 1
        path_buf.append(start)
        dfs(start, nxt, top_cf[start])
        path_buf.pop()
        visited[start] = 0
        if node_limit_hit:
            break

    if node_limit_hit:
        for w in unique_words:
            truncated.add(w)

    mode = stats.mode
    for w in unique_words:
        recs = found_by_word[w]
        if recs:
            results[w] = _pack_word_result(w, recs, truncated=(w in truncated), mode=mode)
            stats.exact_words_found += 1
            stats.total_paths_found += len(recs)

    stats.nodes_visited = nodes_visited
    stats.truncated_words = sorted(truncated)
    stats.node_limit_hit = node_limit_hit
    stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, stats


def find_free_paths_tolerant(
    cands,
    word,
    max_sub=1,
    low=None,
    neighbor_map=None,
    max_paths=None,
    max_nodes=None,
):
    """Single-word tolerant free-path search allowing up to `max_sub` substitutions
    from 2nd/3rd candidates ONLY in low-confidence cells (`low`).

    Returns (match_or_None, nodes_visited, truncated).
    """
    if not cands or not cands[0] or not word:
        return None, 0, False

    rows = len(cands)
    cols = len(cands[0])
    n = rows * cols
    adj = _build_flat_neighbors(rows, cols, neighbor_map)
    if low is None:
        low = low_cells(cands)
    low_flat = bytearray(n)
    for r, c in low:
        if 0 <= r < rows and 0 <= c < cols:
            low_flat[r * cols + c] = 1

    # Flatten candidate lookup tables per cell: {char: (rank, conf)}
    cell_opts = [{} for _ in range(n)]
    for r in range(rows):
        base = r * cols
        row = cands[r]
        for c in range(cols):
            idx = base + c
            d = {}
            is_low = bool(low_flat[idx])
            for rank, (ch, conf) in enumerate(row[c]):
                if rank == 0 or is_low:
                    if ch not in d:
                        d[ch] = (rank, float(conf))
            cell_opts[idx] = d

    wlen = len(word)
    visited = bytearray(n)
    path_buf = []
    records = []
    best_subs = max_sub + 1
    nodes_visited = 0
    truncated = False

    def dfs(u, pos, subs, score):
        nonlocal nodes_visited, best_subs, truncated
        nodes_visited += 1
        if max_nodes is not None and nodes_visited > max_nodes:
            truncated = True
            return
        if subs > best_subs:
            return
        if pos == wlen:
            if subs < best_subs:
                records.clear()
                best_subs = subs
            if max_paths is not None and len(records) >= max_paths:
                truncated = True
                return
            records.append(_make_path_record(word, path_buf, cols, score, subs))
            return

        need = word[pos]
        for v in adj[u]:
            if visited[v]:
                continue
            info = cell_opts[v].get(need)
            if info is None:
                continue
            rank, conf = info
            ns = subs + (1 if rank > 0 else 0)
            if ns > max_sub or ns > best_subs:
                continue
            visited[v] = 1
            path_buf.append(v)
            dfs(v, pos + 1, ns, score + conf)
            path_buf.pop()
            visited[v] = 0
            if truncated and max_nodes is not None and nodes_visited > max_nodes:
                return

    first_ch = word[0]
    for start in range(n):
        info = cell_opts[start].get(first_ch)
        if info is None:
            continue
        rank, conf = info
        ns = 1 if rank > 0 else 0
        if ns > max_sub:
            continue
        visited[start] = 1
        path_buf.append(start)
        dfs(start, 1, ns, conf)
        path_buf.pop()
        visited[start] = 0
        if truncated and max_nodes is not None and nodes_visited > max_nodes:
            break

    mode = "bounded" if (max_paths is not None or max_nodes is not None) else "exhaustive"
    return _pack_word_result(word, records, truncated=truncated, mode=mode), nodes_visited, truncated


def search_free_path_all(
    cands,
    words,
    neighbor_map=None,
    tolerant=True,
    max_paths_per_word=None,
    max_nodes=None,
    return_meta=False,
    dedup_reversed_palindromes=False,
):
    """Search all target words with free-path (8-neighbor, no cell reuse) matching.

    Exact Trie+Backtracking runs across all words in one pass. If `tolerant=True`,
    missing words of length >= 3 retry with 1-2 substitutions restricted strictly
    to low-confidence cells (`ar_wordsearch.search.low_cells`).

    Returns `found` dict by default (drop-in compatible with `search_all`), or
    `(found, stats)` when `return_meta=True`.
    """
    t0 = time.perf_counter()
    unique_words = list(dict.fromkeys(w for w in words if w))
    found, stats = find_free_paths_exact(
        cands,
        unique_words,
        neighbor_map=neighbor_map,
        max_paths_per_word=max_paths_per_word,
        max_nodes=max_nodes,
        dedup_reversed_palindromes=dedup_reversed_palindromes,
    )

    if tolerant and cands and cands[0]:
        missing = [w for w in unique_words if found.get(w) is None and len(w) >= 3]
        if missing:
            low = low_cells(cands)
            for w in missing:
                max_sub = 1 if len(w) < 6 else 2
                m, n_vis, trunc = find_free_paths_tolerant(
                    cands,
                    w,
                    max_sub=max_sub,
                    low=low,
                    neighbor_map=neighbor_map,
                    max_paths=max_paths_per_word,
                    max_nodes=max_nodes,
                )
                stats.nodes_visited += n_vis
                if trunc and w not in stats.truncated_words:
                    stats.truncated_words.append(w)
                if m is not None:
                    found[w] = m
                    stats.tolerant_words_found += 1
                    stats.total_paths_found += m["path_count"]

    stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if return_meta:
        return found, stats
    return found
