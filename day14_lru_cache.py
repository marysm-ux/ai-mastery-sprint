import time
from typing import Dict, Optional


class _Node:
    """Doubly linked list node optimized with __slots__ for lower memory footprint."""

    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: int = 0, value: int = 0) -> None:
        self.key: int = key
        self.value: int = value
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None


class LRUCache:
    """
    Least Recently Used (LRU) Cache built from scratch using a Hash Map
    and a Doubly Linked List with sentinel boundaries.

    Time Complexity: O(1) for both get() and put().
    Space Complexity: O(capacity).
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("Cache capacity must be a positive integer.")
        self.capacity: int = capacity
        self.cache: Dict[int, _Node] = {}

        # Sentinel nodes: head.next = Most Recently Used (MRU), tail.prev = Least Recently Used (LRU)
        self.head = _Node()
        self.tail = _Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: _Node) -> None:
        prev_node = node.prev
        next_node = node.next
        if prev_node is not None and next_node is not None:
            prev_node.next = next_node
            next_node.prev = prev_node

    def _insert_mru(self, node: _Node) -> None:
        first = self.head.next
        self.head.next = node
        node.prev = self.head
        node.next = first
        if first is not None:
            first.prev = node

    def get(self, key: int) -> int:
        node = self.cache.get(key)
        if node is None:
            return -1
        # Promote accessed node to MRU position in O(1)
        self._remove(node)
        self._insert_mru(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        existing = self.cache.get(key)
        if existing is not None:
            existing.value = value
            self._remove(existing)
            self._insert_mru(existing)
            return

        if len(self.cache) >= self.capacity:
            lru_node = self.tail.prev
            if lru_node is not None and lru_node is not self.head:
                self._remove(lru_node)
                del self.cache[lru_node.key]

        new_node = _Node(key, value)
        self._insert_mru(new_node)
        self.cache[key] = new_node


if __name__ == "__main__":
    print("Testing O(1) LRU Cache (LeetCode #146)...")
    lru = LRUCache(capacity=2)
    lru.put(1, 10)
    lru.put(2, 20)
    assert lru.get(1) == 10   # Key 1 becomes MRU; Key 2 is now LRU
    lru.put(3, 30)            # Evicts Key 2
    assert lru.get(2) == -1
    lru.put(4, 40)            # Evicts Key 1
    assert lru.get(1) == -1
    assert lru.get(3) == 30
    assert lru.get(4) == 40
    print("All assertions passed.")

    # Throughput benchmark: 100,000 mixed put/get operations
    bench_cache = LRUCache(capacity=1_000)
    start = time.perf_counter()
    for i in range(100_000):
        bench_cache.put(i % 2_000, i)
        _ = bench_cache.get((i * 7) % 2_000)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(f"Benchmark: Executed 200,000 O(1) cache ops in {elapsed_ms:.2f} ms")