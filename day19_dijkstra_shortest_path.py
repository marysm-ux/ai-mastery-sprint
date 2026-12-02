import heapq
import math
import time
from typing import Dict, List, Tuple


def network_delay_time(times: List[Tuple[int, int, int]], n: int, k: int) -> int:
    """
    LeetCode #743: Computes the minimum time for a signal sent from node `k`
    to reach all `n` nodes in a weighted directed graph (non-negative weights).
    Returns -1 if any node is unreachable.

    Time Complexity: O((V + E) log V) using a binary min-heap with lazy deletion.
    Space Complexity: O(V + E) for the adjacency list and distance table.
    """
    graph: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(1, n + 1)}
    for u, v, weight in times:
        graph[u].append((v, weight))

    best_dist: List[float] = [math.inf] * (n + 1)
    best_dist[k] = 0.0
    min_heap: List[Tuple[float, int]] = [(0.0, k)]

    while min_heap:
        curr_dist, node = heapq.heappop(min_heap)
        # Skip stale heap entries already superseded by a shorter path
        if curr_dist > best_dist[node]:
            continue

        for neighbor, weight in graph[node]:
            cand_dist = curr_dist + weight
            if cand_dist < best_dist[neighbor]:
                best_dist[neighbor] = cand_dist
                heapq.heappush(min_heap, (cand_dist, neighbor))

    max_delay = max(best_dist[1:])
    return -1 if math.isinf(max_delay) else int(max_delay)


if __name__ == "__main__":
    print("Testing Dijkstra's Shortest Path Algorithm (LeetCode #743)...")

    # Case 1: Standard reachable network -> max delay = 2
    assert network_delay_time([(2, 1, 1), (2, 3, 1), (3, 4, 1)], n=4, k=2) == 2
    # Case 2: Faster multi-hop detour (1 -> 2 -> 3 costs 3 vs direct 1 -> 3 costs 10)
    assert network_delay_time([(1, 2, 1), (2, 3, 2), (1, 3, 10)], n=3, k=1) == 3
    # Case 3: Disconnected node -> returns -1
    assert network_delay_time([(1, 2, 1)], n=3, k=1) == -1
    print("All assertions passed.")

    # Throughput benchmark: 25,000-node weighted DAG with ~75,000 edges
    n_nodes = 25_000
    bench_edges: List[Tuple[int, int, int]] = []
    for i in range(1, n_nodes):
        bench_edges.append((i, i + 1, (i % 7) + 1))
        if i + 2 <= n_nodes:
            bench_edges.append((i, i + 2, (i % 5) + 2))
        if i + 5 <= n_nodes:
            bench_edges.append((i, i + 5, (i % 11) + 4))

    start = time.perf_counter()
    delay = network_delay_time(bench_edges, n=n_nodes, k=1)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert delay > 0
    print(
        f"Benchmark: Computed shortest paths across {n_nodes:,} nodes and {len(bench_edges):,} edges "
        f"in {elapsed_ms:.2f} ms (Max Network Delay: {delay})"
    )