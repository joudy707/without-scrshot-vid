"""Bonus B2: Free-path (Wasla-style) word search using Trie + Backtracking."""

from .trie import Trie, TrieNode
from .engine import (
    find_free_paths_exact,
    find_free_paths_tolerant,
    search_free_path_all,
    SearchStats,
)

__all__ = [
    "Trie",
    "TrieNode",
    "find_free_paths_exact",
    "find_free_paths_tolerant",
    "search_free_path_all",
    "SearchStats",
]
