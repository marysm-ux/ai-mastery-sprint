import time
from typing import Dict


class TrieNode:
    """Memory-compact Trie node using __slots__ to eliminate per-node __dict__ overhead."""

    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: Dict[str, "TrieNode"] = {}
        self.is_end: bool = False


class PrefixTrie:
    """
    Prefix Tree (LeetCode #208) extended with longest-prefix matching for
    high-speed API gateway routing and security rule lookups.

    Time Complexity: O(L) for insert, search, starts_with, and longest_prefix_match,
                     where L is the length of the input string.
    Space Complexity: O(total unique prefix characters stored).
    """

    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            child = node.children.get(ch)
            if child is None:
                child = TrieNode()
                node.children[ch] = child
            node = child
        node.is_end = True

    def search(self, word: str) -> bool:
        node = self._traverse(word)
        return node is not None and node.is_end

    def starts_with(self, prefix: str) -> bool:
        return self._traverse(prefix) is not None

    def longest_prefix_match(self, text: str) -> str:
        """Returns the longest inserted rule that is a prefix of `text` (or empty string)."""
        node = self.root
        last_match_idx = -1
        for idx, ch in enumerate(text):
            node = node.children.get(ch)
            if node is None:
                break
            if node.is_end:
                last_match_idx = idx
        return text[: last_match_idx + 1] if last_match_idx >= 0 else ""

    def _traverse(self, text: str) -> TrieNode | None:
        node = self.root
        for ch in text:
            node = node.children.get(ch)
            if node is None:
                return None
        return node


if __name__ == "__main__":
    print("Testing Prefix Tree / Trie (LeetCode #208)...")

    trie = PrefixTrie()
    trie.insert("/api/v1/simulate")
    trie.insert("/api/v1/simulate/portfolio")
    trie.insert("/health")

    assert trie.search("/health") is True
    assert trie.search("/api/v1") is False
    assert trie.starts_with("/api/v1") is True
    assert trie.longest_prefix_match("/api/v1/simulate/portfolio?seed=42") == "/api/v1/simulate/portfolio"
    assert trie.longest_prefix_match("/api/v1/simulate/ticker") == "/api/v1/simulate"
    assert trie.longest_prefix_match("/unknown") == ""
    print("All assertions passed.")

    # Throughput benchmark: 50,000 route/rule insertions + 50,000 prefix lookups
    n_rules = 50_000
    rules = [f"/api/v1/service_{i % 250}/endpoint_{i}" for i in range(n_rules)]

    bench_trie = PrefixTrie()
    t0 = time.perf_counter()
    for r in rules:
        bench_trie.insert(r)
    insert_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    hits = sum(1 for r in rules if bench_trie.search(r))
    query_ms = (time.perf_counter() - t1) * 1000.0

    assert hits == n_rules
    print(
        f"Benchmark: Inserted {n_rules:,} routes in {insert_ms:.2f} ms | "
        f"Queried {n_rules:,} routes in {query_ms:.2f} ms"
    )