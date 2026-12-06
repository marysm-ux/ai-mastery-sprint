import time
from typing import Dict, List, Sequence, Tuple


def tarjan_scc(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """
    Iterative Tarjan's Strongly Connected Components (SCC) algorithm.
    Returns SCCs in reverse topological order (sinks/callees before sources/callers).

    Time Complexity: O(V + E)
    Space Complexity: O(V + E) with zero Python recursion-depth risk.
    """
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)

    index_counter = 0
    indices = [-1] * num_nodes
    lowlink = [0] * num_nodes
    on_stack = [False] * num_nodes
    tarjan_stack: List[int] = []
    sccs: List[List[int]] = []

    for start in range(num_nodes):
        if indices[start] != -1:
            continue

        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        call_stack: List[Tuple[int, int]] = [(start, 0)]

        while call_stack:
            u, edge_idx = call_stack[-1]
            neighbors = adj[u]
            if edge_idx < len(neighbors):
                call_stack[-1] = (u, edge_idx + 1)
                v = neighbors[edge_idx]
                if indices[v] == -1:
                    indices[v] = lowlink[v] = index_counter
                    index_counter += 1
                    tarjan_stack.append(v)
                    on_stack[v] = True
                    call_stack.append((v, 0))
                elif on_stack[v]:
                    if indices[v] < lowlink[u]:
                        lowlink[u] = indices[v]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == indices[u]:
                    component: List[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        component.append(w)
                        if w == u:
                            break
                    sccs.append(component)

    return sccs


def find_cyclic_sccs(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """Returns only SCCs containing a cycle (size > 1 or explicit self-loop)."""
    self_loops = {u for u, v in edges if u == v}
    return [comp for comp in tarjan_scc(num_nodes, edges) if len(comp) > 1 or comp[0] in self_loops]


if __name__ == "__main__":
    print("Testing Iterative Tarjan's SCC Algorithm...")

    # Graph: cycle (0 <-> 1 -> 2 -> 0), bridge 2 -> 3, self-loop 3 -> 3, sink 3 -> 4
    sample_edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 3), (3, 4)]
    comps = tarjan_scc(5, sample_edges)
    comp_sets = [set(c) for c in comps]

    # Reverse topological order: sink {4} before {3} before {0, 1, 2}
    assert comp_sets == [{4}, {3}, {0, 1, 2}]
    cycles = [set(c) for c in find_cyclic_sccs(5, sample_edges)]
    assert cycles == [{3}, {0, 1, 2}]
    print("All assertions passed.")

    # Deep 50,000-node cycle benchmark (would crash recursive Tarjan with RecursionError)
    n_nodes = 50_000
    bench_edges: List[Tuple[int, int]] = [(i, (i + 1) % n_nodes) for i in range(n_nodes)]
    # Add cross-chords
    bench_edges.extend((i, (i + 7) % n_nodes) for i in range(0, n_nodes, 2))

    t0 = time.perf_counter()
    result = tarjan_scc(n_nodes, bench_edges)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(result) == 1 and len(result[0]) == n_nodes
    print(
        f"Benchmark: Decomposed {n_nodes:,}-node, {len(bench_edges):,}-edge cyclic graph "
        f"into {len(result)} SCC in {elapsed_ms:.2f} ms."
    )