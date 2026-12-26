"""Prefix Trie supporting arbitrary Unicode alphabets (English and Arabic)."""


class TrieNode:
    __slots__ = ("children", "word", "min_remaining")

    def __init__(self):
        self.children = {}
        self.word = None
        self.min_remaining = 0


class Trie:
    """Classical prefix Trie for early pruning during grid backtracking.

    Operates on logical character sequences without altering Unicode ordering
    (so Arabic words remain in logical reading order).
    """

    def __init__(self, words=None):
        self.root = TrieNode()
        self.word_count = 0
        self.max_len = 0
        if words:
            for w in words:
                self.insert(w)

    def insert(self, word):
        if not word:
            return
        node = self.root
        remaining = len(word)
        if node.min_remaining == 0 or remaining < node.min_remaining:
            node.min_remaining = remaining
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = TrieNode()
                node.children[ch] = nxt
            remaining -= 1
            if remaining > 0 and (nxt.min_remaining == 0 or remaining < nxt.min_remaining):
                nxt.min_remaining = remaining
            node = nxt
        if node.word is None:
            self.word_count += 1
        node.word = word
        if len(word) > self.max_len:
            self.max_len = len(word)

    def step(self, node, ch):
        """Return the child node for `ch`, or None if no word has this prefix."""
        return node.children.get(ch)

    def starts_with(self, prefix):
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return False
        return True

    def has_word(self, word):
        node = self.root
        for ch in word:
            node = node.children.get(ch)
            if node is None:
                return False
        return node.word == word
