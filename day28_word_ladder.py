import time
from collections import defaultdict, deque
from typing import Dict, List, Sequence, Set, Tuple


def ladder_length_bfs(begin_word: str, end_word: str, word_list: Sequence[str]) -> int:
    """
    LeetCode #127 (Word Ladder) — Standard BFS with wildcard adjacency buckets.
    Returns the number of words in the shortest transformation sequence, or 0 if unreachable.

    Time Complexity:  O(N * L^2) where N = len(word_list), L = word length
    Space Complexity: O(N * L^2)
    """
    word_set = set(word_list)
    if end_word not in word_set:
        return 0

    word_len = len(begin_word)
    buckets: Dict[str, List[str]] = defaultdict(list)
    for word in word_set:
        for i in range(word_len):
            buckets[word[:i] + "*" + word[i + 1 :]].append(word)

    queue: deque[Tuple[str, int]] = deque([(begin_word, 1)])
    visited: Set[str] = {begin_word}

    while queue:
        curr, dist = queue.popleft()
        for i in range(word_len):
            pattern = curr[:i] + "*" + curr[i + 1 :]
            for nxt in buckets[pattern]:
                if nxt == end_word:
                    return dist + 1
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, dist + 1))
            buckets[pattern].clear()

    return 0


def ladder_length_bidirectional(begin_word: str, end_word: str, word_list: Sequence[str]) -> int:
    """
    Bidirectional BFS: expands the smaller frontier at each step to shrink search
    volume from O(b^d) down to O(b^(d/2)).
    """
    word_set = set(word_list)
    if end_word not in word_set:
        return 0
    if begin_word == end_word:
        return 1

    front: Set[str] = {begin_word}
    back: Set[str] = {end_word}
    visited: Set[str] = {begin_word, end_word}
    steps = 1
    alphabet = "abcdefghijklmnopqrstuvwxyz"

    while front and back:
        if len(front) > len(back):
            front, back = back, front

        next_front: Set[str] = set()
        for word in front:
            for i in range(len(word)):
                prefix = word[:i]
                suffix = word[i + 1 :]
                orig = word[i]
                for ch in alphabet:
                    if ch == orig:
                        continue
                    cand = prefix + ch + suffix
                    if cand in back:
                        return steps + 1
                    if cand in word_set and cand not in visited:
                        visited.add(cand)
                        next_front.add(cand)
        front = next_front
        steps += 1

    return 0


def find_shortest_ladder(begin_word: str, end_word: str, word_list: Sequence[str]) -> List[str]:
    """Reconstructs one shortest valid transformation path from begin_word to end_word."""
    word_set = set(word_list)
    if end_word not in word_set:
        return []

    word_len = len(begin_word)
    buckets: Dict[str, List[str]] = defaultdict(list)
    for word in word_set:
        for i in range(word_len):
            buckets[word[:i] + "*" + word[i + 1 :]].append(word)

    parent: Dict[str, str] = {}
    queue: deque[str] = deque([begin_word])
    visited: Set[str] = {begin_word}

    while queue:
        curr = queue.popleft()
        if curr == end_word:
            path = [end_word]
            while path[-1] != begin_word:
                path.append(parent[path[-1]])
            path.reverse()
            return path

        for i in range(word_len):
            pattern = curr[:i] + "*" + curr[i + 1 :]
            for nxt in buckets[pattern]:
                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = curr
                    queue.append(nxt)
            buckets[pattern].clear()

    return []


if __name__ == "__main__":
    print("Testing Word Ladder — Standard vs Bidirectional BFS (LC #127)...")

    sample_dict = ["hot", "dot", "dog", "lot", "log", "cog"]
    assert ladder_length_bfs("hit", "cog", sample_dict) == 5
    assert ladder_length_bidirectional("hit", "cog", sample_dict) == 5
    assert ladder_length_bidirectional("hit", "cog", ["hot", "dot", "dog", "lot", "log"]) == 0

    path = find_shortest_ladder("hit", "cog", sample_dict)
    assert len(path) == 5 and path[0] == "hit" and path[-1] == "cog"
    print(f"All assertions passed. Shortest path: {' -> '.join(path)}")

    # Benchmark: dense 4-letter synthetic dictionary (a..f)^4 = 1,296 words
    chars = "abcdef"
    dense_dict = [a + b + c + d for a in chars for b in chars for c in chars for d in chars]

    t0 = time.perf_counter()
    d_bfs = ladder_length_bfs("aaaa", "ffff", dense_dict)
    bfs_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    d_bi = ladder_length_bidirectional("aaaa", "ffff", dense_dict)
    bi_ms = (time.perf_counter() - t1) * 1000.0

    assert d_bfs == d_bi == 5
    print(
        f"Benchmark ({len(dense_dict):,} words, 'aaaa' -> 'ffff', len={d_bi}): "
        f"Standard BFS={bfs_ms:.2f} ms | Bidirectional BFS={bi_ms:.2f} ms."
    )