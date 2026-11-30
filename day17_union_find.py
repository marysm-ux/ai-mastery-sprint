import time
from typing import List, Tuple


class DisjointSetUnion:
    """
    Disjoint Set Union (Union-Find) with iterative path halving and union by rank.
    Time Complexity: O(alpha(n)) amortized per find() and union().
    Space Complexity: O(n).
    """

    def __init__(self, n: int) -> None:
        self.parent: List[int] = list(range(n + 1))
        self.rank: List[int] = [0] * (n + 1)

    def find(self, x: int) -> int:
        # Iterative path halving avoids Python recursion limits on deep chains
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, u: int, v: int) -> bool:
        root_u = self.find(u)
        root_v = self.find(v)
        if root_u == root_v:
            return False  # Already connected -> edge creates a cycle

        if self.rank[root_u] < self.rank[root_v]:
            self.parent[root_u] = root_v
        elif self.rank[root_u] > self.rank[root_v]:
            self.parent[root_v] = root_u
        else:
            self.parent[root_v] = root_u
            self.rank[root_u] += 1
        return True


def find_redundant_connection(edges: List[Tuple[int, int]]) -> Tuple[int, int]:
    """
    LeetCode #684: Returns the last edge that can be removed so that the
    resulting undirected graph of n nodes is a tree.
    """
    dsu = DisjointSetUnion(len(edges))
    for u, v in edges:
        if not dsu.union(u, v):
            return (u, v)
    return (-1, -1)


if __name__ == "__main__":
    print("Testing Disjoint Set Union (LeetCode #684: Redundant Connection)...")

    assert find_redundant_connection([(1, 2), (1, 3), (2, 3)]) == (2, 3)
    assert find_redundant_connection([(1, 2), (2, 3), (3, 4), (1, 4), (1, 5)]) == (1, 4)
    print("All assertions passed.")

    # Throughput benchmark: 100,000-node tree + 1 closing cycle edge
    n_nodes = 100_000
    bench_edges = [(i, i + 1) for i in range(1, n_nodes)] + [(1, n_nodes)]

    start = time.perf_counter()
    redundant = find_redundant_connection(bench_edges)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert redundant == (1, n_nodes)
    print(
        f"Benchmark: Processed {len(bench_edges):,} edges via DSU in {elapsed_ms:.2f} ms "
        f"(Detected cycle edge: {redundant})"
    )