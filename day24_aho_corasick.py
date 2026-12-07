import time
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple


class _ACNode:
    __slots__ = ("children", "fail", "outputs")

    def __init__(self) -> None:
        self.children: Dict[str, "_ACNode"] = {}
        self.fail: Optional["_ACNode"] = None
        self.outputs: List[str] = []


class AhoCorasickAutomaton:
    """
    Multi-pattern exact string matching automaton.
    - Build time:  O(m) where m = sum of all pattern lengths
    - Search time: O(n + z) where n = text length, z = total matches emitted
    """

    def __init__(self, patterns: Iterable[str]) -> None:
        self.root = _ACNode()
        self._build(patterns)

    def _build(self, patterns: Iterable[str]) -> None:
        seen = set()
        for pat in patterns:
            if not pat or pat in seen:
                continue
            seen.add(pat)
            node = self.root
            for ch in pat:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = _ACNode()
                    node.children[ch] = nxt
                node = nxt
            node.outputs.append(pat)

        # BFS to construct failure links and propagate dictionary suffix outputs
        queue: deque[_ACNode] = deque()
        for child in self.root.children.values():
            child.fail = self.root
            queue.append(child)

        while queue:
            curr = queue.popleft()
            for ch, child in curr.children.items():
                fail_state = curr.fail
                while fail_state is not None and ch not in fail_state.children:
                    fail_state = fail_state.fail
                child.fail = fail_state.children[ch] if fail_state is not None else self.root
                if child.fail.outputs:
                    child.outputs.extend(child.fail.outputs)
                queue.append(child)

    def search(self, text: str) -> List[Tuple[int, str]]:
        """Returns (start_index, matched_pattern) for every match in `text`."""
        matches: List[Tuple[int, str]] = []
        node: Optional[_ACNode] = self.root

        for idx, ch in enumerate(text):
            while node is not None and ch not in node.children:
                node = node.fail
            node = node.children[ch] if node is not None else self.root
            if node.outputs:
                for pat in node.outputs:
                    matches.append((idx - len(pat) + 1, pat))
        return matches


if __name__ == "__main__":
    print("Testing Aho-Corasick Multi-Pattern Automaton...")

    # Classic Aho-Corasick test vector (overlapping & nested dictionary suffixes)
    ac = AhoCorasickAutomaton(["he", "she", "his", "hers"])
    hits = ac.search("ushers")
    assert sorted(hits) == [(1, "she"), (2, "he"), (2, "hers")]

    # Overlapping repeating pattern test
    ac_rep = AhoCorasickAutomaton(["aa", "aaa"])
    assert sorted(ac_rep.search("aaaa")) == [(0, "aa"), (0, "aaa"), (1, "aa"), (1, "aaa"), (2, "aa")]
    assert ac.search("xyz") == []
    print("All assertions passed.")

    # Security-scanner benchmark: 200 distinct sink/secret signatures across 250,000 chars
    signatures = [f"vuln_signature_{i:03d}" for i in range(197)] + [
        "os.system(",
        "pickle.loads(",
        "IGNORE PREVIOUS INSTRUCTIONS",
    ]
    automaton = AhoCorasickAutomaton(signatures)
    corpus = ("def safe_fn(x): return x + 1\n" * 8_500) + "os.system(cmd)\n# IGNORE PREVIOUS INSTRUCTIONS\n"

    t0 = time.perf_counter()
    found = automaton.search(corpus)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    matched_names = {pat for _, pat in found}
    assert matched_names == {"os.system(", "IGNORE PREVIOUS INSTRUCTIONS"}
    print(
        f"Benchmark: Scanned {len(corpus):,} chars against {len(signatures)} patterns "
        f"in {elapsed_ms:.2f} ms ({len(found)} hits)."
    )