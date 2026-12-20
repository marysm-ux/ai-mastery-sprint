import time
from typing import Dict, List


class _TrieNode:
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: Dict[str, "_TrieNode"] = {}
        self.is_end: bool = False


class WildcardTrie:
    """
    LeetCode #208 (Implement Trie) + LeetCode #211 (Add and Search Words with '.' wildcard).
    - insert / search / starts_with: O(L) where L = word length
    - search_wildcard: O(L) without wildcards, bounded DFS over branching '.' slots
    """

    def __init__(self) -> None:
        self._root = _TrieNode()

    def insert(self, word: str) -> None:
        node = self._root
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        node.is_end = True

    def search(self, word: str) -> bool:
        node = self._walk(word)
        return node is not None and node.is_end

    def starts_with(self, prefix: str) -> bool:
        return self._walk(prefix) is not None

    def search_wildcard(self, pattern: str) -> bool:
        n = len(pattern)

        def dfs(idx: int, node: _TrieNode) -> bool:
            if idx == n:
                return node.is_end
            ch = pattern[idx]
            if ch == ".":
                for child in node.children.values():
                    if dfs(idx + 1, child):
                        return True
                return False
            nxt = node.children.get(ch)
            if nxt is None:
                return False
            return dfs(idx + 1, nxt)

        return dfs(0, self._root)

    def autocomplete(self, prefix: str, limit: int = 10) -> List[str]:
        start = self._walk(prefix)
        if start is None:
            return []
        results: List[str] = []

        def collect(node: _TrieNode, path: List[str]) -> None:
            if len(results) >= limit:
                return
            if node.is_end:
                results.append("".join(path))
            for ch in sorted(node.children.keys()):
                path.append(ch)
                collect(node.children[ch], path)
                path.pop()

        collect(start, list(prefix))
        return results

    def _walk(self, text: str) -> _TrieNode | None:
        node = self._root
        for ch in text:
            nxt = node.children.get(ch)
            if nxt is None:
                return None
            node = nxt
        return node


if __name__ == "__main__":
    print("Testing Prefix Tree & Wildcard Trie (LeetCode #208 / #211)...")

    trie = WildcardTrie()
    for word in ("apple", "app", "bad", "dad", "mad", "aegis", "agent"):
        trie.insert(word)

    assert trie.search("apple") is True
    assert trie.search("app") is True
    assert trie.search("appl") is False
    assert trie.starts_with("appl") is True

    # LC #211 wildcard queries
    assert trie.search_wildcard("pad") is False
    assert trie.search_wildcard("bad") is True
    assert trie.search_wildcard(".ad") is True
    assert trie.search_wildcard("b..") is True
    assert trie.search_wildcard("....") is False
    assert trie.autocomplete("a") == ["aegis", "agent", "app", "apple"]
    print("All assertions passed.")

    # Throughput benchmark: 50,000 inserted path-like keys + 50,000 prefix/exact lookups
    bench = WildcardTrie()
    keys = [f"pkg_{i // 100}/mod_{i % 100}.py" for i in range(50_000)]

    t0 = time.perf_counter()
    for k in keys:
        bench.insert(k)
    insert_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    hits = sum(1 for k in keys if bench.search(k))
    query_ms = (time.perf_counter() - t1) * 1000.0

    assert hits == 50_000
    print(
        f"Benchmark (50,000 keys): insert={insert_ms:.2f} ms | "
        f"exact lookups={query_ms:.2f} ms."
    )