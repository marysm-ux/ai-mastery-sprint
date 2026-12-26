import time
from collections import deque
from typing import Deque, List, Sequence, Tuple


def find_topological_order(
    num_nodes: int, prerequisites: Sequence[Tuple[int, int]]
) -> List[int]:
    """
    LeetCode #207 & #210 (Course Schedule I & II) — Kahn's BFS Topological Sort.
    Each pair (task, prereq) means `prereq` must execute before `task`.
    Returns a valid execution order if acyclic, or [] if a dependency cycle exists.

    Time Complexity:  O(V + E)
    Space Complexity: O(V + E)
    """
    if num_nodes < 0:
        raise ValueError("num_nodes must be non-negative")

    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    indegree: List[int] = [0] * num_nodes

    for task, prereq in prerequisites:
        adj[prereq].append(task)
        indegree[task] += 1

    queue: Deque[int] = deque(i for i in range(num_nodes) if indegree[i] == 0)
    order: List[int] = []

    while queue:
        curr = queue.popleft()
        order.append(curr)
        for nxt in adj[curr]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    return order if len(order) == num_nodes else []


def can_finish(num_nodes: int, prerequisites: Sequence[Tuple[int, int]]) -> bool:
    return len(find_topological_order(num_nodes, prerequisites)) == num_nodes


if __name__ == "__main__":
    print("Testing Kahn's BFS Topological Sort & Cycle Detection (LC #207 / #210)...")

    # Valid DAG: 0 -> {1, 2} -> 3
    order = find_topological_order(4, [(1, 0), (2, 0), (3, 1), (3, 2)])
    assert len(order) == 4
    assert order[0] == 0 and order[-1] == 3
    assert set(order) == {0, 1, 2, 3}

    # Direct cycle: 0 <-> 1
    assert can_finish(2, [(1, 0), (0, 1)]) is False
    assert find_topological_order(2, [(1, 0), (0, 1)]) == []

    # Partial cycle embedded inside larger graph: 0 -> 1 -> 2 -> 1
    assert can_finish(3, [(1, 0), (2, 1), (1, 2)]) is False
    assert can_finish(3, []) is True
    print("All assertions passed.")

    # Throughput benchmark: 50,000-node layered agent tool DAG (100,000 edges)
    n = 50_000
    edges = [(i, i - 1) for i in range(1, n)] + [(i, i - 2) for i in range(2, n)]
    t0 = time.perf_counter()
    res = find_topological_order(n, edges)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(res) == n and res[0] == 0 and res[-1] == n - 1
    print(f"Benchmark: Topologically sorted {n:,} nodes / {len(edges):,} edges in {elapsed_ms:.2f} ms.")