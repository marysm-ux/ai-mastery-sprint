from collections import deque
import time
from typing import List, Tuple


def resolve_execution_order(num_modules: int, dependencies: List[Tuple[int, int]]) -> List[int]:
    """
    Computes a valid topological ordering of modules given (module, prerequisite) pairs
    using Kahn's Algorithm (BFS). Returns an empty list if a cyclic dependency exists.

    Time Complexity: O(V + E), where V = num_modules and E = len(dependencies).
    Space Complexity: O(V + E) for the adjacency list and in-degree array.
    """
    adj: List[List[int]] = [[] for _ in range(num_modules)]
    in_degree: List[int] = [0] * num_modules

    for module, prereq in dependencies:
        adj[prereq].append(module)
        in_degree[module] += 1

    ready_queue: deque[int] = deque(i for i in range(num_modules) if in_degree[i] == 0)
    order: List[int] = []

    while ready_queue:
        current = ready_queue.popleft()
        order.append(current)

        for dependent in adj[current]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                ready_queue.append(dependent)

    # If not all nodes were processed, at least one cycle blocked resolution
    return order if len(order) == num_modules else []


if __name__ == "__main__":
    print("Testing Kahn's Algorithm Topological Sort & Cycle Detection (LeetCode #210)...")

    # Case 1: Valid DAG (0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3)
    valid_deps = [(1, 0), (2, 0), (3, 1), (3, 2)]
    valid_order = resolve_execution_order(4, valid_deps)
    print(f"Valid DAG order: {valid_order}")
    assert len(valid_order) == 4 and valid_order[0] == 0 and valid_order[-1] == 3

    # Case 2: Cyclic graph (0 -> 1 -> 2 -> 0)
    cyclic_deps = [(1, 0), (2, 1), (0, 2)]
    cyclic_order = resolve_execution_order(3, cyclic_deps)
    print(f"Cyclic Graph result: {cyclic_order} (Expected: [])")
    assert cyclic_order == []
    print("All assertions passed.")

    # Throughput benchmark: 50,000-node DAG with ~100,000 edges
    n_nodes = 50_000
    bench_edges = [(i, i - 1) for i in range(1, n_nodes)] + [
        (i, i - 2) for i in range(2, n_nodes)
    ]
    start = time.perf_counter()
    resolved = resolve_execution_order(n_nodes, bench_edges)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(resolved) == n_nodes
    print(
        f"\nBenchmark: Topologically sorted {n_nodes:,} nodes and {len(bench_edges):,} edges "
        f"in {elapsed_ms:.2f} ms"
    )