import time
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple


class DisjointSetUnion:
    """
    Union-Find with Path Compression and Union by Rank.
    Amortized Time Complexity: O(alpha(N)) ~ O(1) per find() and union().
    Space Complexity: O(N)
    """

    def __init__(self, n: int) -> None:
        self.parent: List[int] = list(range(n))
        self.rank: List[int] = [0] * n
        self.components: int = n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.components -= 1
        return True


def find_redundant_connection(edges: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """
    LeetCode #684 (Redundant Connection).
    Returns the first edge (1-indexed nodes) that introduces a cycle into a tree.
    """
    dsu = DisjointSetUnion(len(edges) + 1)
    for u, v in edges:
        if not dsu.union(u, v):
            return (u, v)
    raise ValueError("Graph contains no cycle")


def accounts_merge(accounts: Sequence[Sequence[str]]) -> List[List[str]]:
    """
    LeetCode #721 (Accounts Merge).
    Merges accounts sharing any common email into sorted equivalence classes.
    """
    dsu = DisjointSetUnion(len(accounts))
    email_to_owner: Dict[str, int] = {}

    for idx, acc in enumerate(accounts):
        for email in acc[1:]:
            prev = email_to_owner.get(email)
            if prev is not None:
                dsu.union(idx, prev)
            else:
                email_to_owner[email] = idx

    grouped: Dict[int, List[str]] = defaultdict(list)
    for email, owner_idx in email_to_owner.items():
        grouped[dsu.find(owner_idx)].append(email)

    merged: List[List[str]] = []
    for root_idx, emails in grouped.items():
        merged.append([accounts[root_idx][0]] + sorted(emails))
    return sorted(merged)


if __name__ == "__main__":
    print("Testing Disjoint Set Union (LC #684 Redundant Connection & LC #721 Accounts Merge)...")

    assert find_redundant_connection([(1, 2), (1, 3), (2, 3)]) == (2, 3)
    assert find_redundant_connection([(1, 2), (2, 3), (3, 4), (1, 4), (1, 5)]) == (1, 4)

    raw_accounts = [
        ["John", "johnsmith@mail.com", "john_newyork@mail.com"],
        ["John", "johnsmith@mail.com", "john00@mail.com"],
        ["Mary", "mary@mail.com"],
        ["John", "johnnybravo@mail.com"],
    ]
    merged = accounts_merge(raw_accounts)
    assert merged == [
        ["John", "john00@mail.com", "john_newyork@mail.com", "johnsmith@mail.com"],
        ["John", "johnnybravo@mail.com"],
        ["Mary", "mary@mail.com"],
    ]
    print("All assertions passed.")

    # Throughput benchmark: 100,000 nodes with 99,999 chain unions + 100,000 finds
    n = 100_000
    dsu = DisjointSetUnion(n)
    t0 = time.perf_counter()
    for i in range(1, n):
        dsu.union(i - 1, i)
    roots = {dsu.find(i) for i in range(n)}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(roots) == 1 and dsu.components == 1
    print(f"Benchmark: 100,000 unions + 100,000 path-compressed finds in {elapsed_ms:.2f} ms.")