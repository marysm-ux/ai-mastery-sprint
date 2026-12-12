import time
from typing import Dict, Optional


class _Node:
    __slots__ = ("key", "val", "prev", "next")

    def __init__(self, key: int = 0, val: int = 0) -> None:
        self.key = key
        self.val = val
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None


class LRUCache:
    """
    LeetCode #146 (LRU Cache) — Doubly Linked List + Hash Map.
    Head sentinel points to Most Recently Used (MRU); tail sentinel points to Least Recently Used (LRU).

    Time Complexity:  O(1) for both get() and put()
    Space Complexity: O(capacity)
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._map: Dict[int, _Node] = {}

        # Sentinel nodes eliminate None boundary branches during pointer rewiring
        self._head = _Node()
        self._tail = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head

    def _unlink(self, node: _Node) -> None:
        prev_node = node.prev
        next_node = node.next
        assert prev_node is not None and next_node is not None
        prev_node.next = next_node
        next_node.prev = prev_node

    def _insert_front(self, node: _Node) -> None:
        first = self._head.next
        assert first is not None
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def get(self, key: int) -> int:
        node = self._map.get(key)
        if node is None:
            return -1
        self._unlink(node)
        self._insert_front(node)
        return node.val

    def put(self, key: int, value: int) -> None:
        existing = self._map.get(key)
        if existing is not None:
            existing.val = value
            self._unlink(existing)
            self._insert_front(existing)
            return

        if len(self._map) >= self.capacity:
            lru = self._tail.prev
            assert lru is not None and lru is not self._head
            self._unlink(lru)
            del self._map[lru.key]

        node = _Node(key, value)
        self._map[key] = node
        self._insert_front(node)


if __name__ == "__main__":
    print("Testing O(1) LRU Cache (LeetCode #146)...")

    cache = LRUCache(2)
    cache.put(1, 10)
    cache.put(2, 20)
    assert cache.get(1) == 10  # 1 becomes MRU, 2 becomes LRU
    cache.put(3, 30)           # evicts 2
    assert cache.get(2) == -1
    cache.put(4, 40)           # evicts 1
    assert cache.get(1) == -1
    assert cache.get(3) == 30
    assert cache.get(4) == 40

    # Updating an existing key refreshes recency without evicting another key
    cache.put(3, 300)
    assert cache.get(3) == 300
    assert cache.get(4) == 40
    print("All assertions passed.")

    # Throughput benchmark: 200,000 mixed put/get operations
    bench = LRUCache(1_024)
    ops = 200_000
    t0 = time.perf_counter()
    hits = 0
    for i in range(ops):
        k = (i * 37) % 2_048
        if i & 1:
            if bench.get(k) != -1:
                hits += 1
        else:
            bench.put(k, i)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Benchmark: Executed {ops:,} O(1) LRU ops ({hits:,} hits) in {elapsed_ms:.2f} ms.")