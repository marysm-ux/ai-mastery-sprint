import heapq
import random
import time
from typing import List, Optional, Sequence, Tuple


class ListNode:
    __slots__ = ("val", "next")

    def __init__(self, val: int = 0, nxt: Optional["ListNode"] = None) -> None:
        self.val = val
        self.next = nxt


def build_linked_list(values: Sequence[int]) -> Optional[ListNode]:
    dummy = ListNode()
    curr = dummy
    for v in values:
        curr.next = ListNode(v)
        curr = curr.next
    return dummy.next


def to_list(head: Optional[ListNode]) -> List[int]:
    out: List[int] = []
    curr = head
    while curr is not None:
        out.append(curr.val)
        curr = curr.next
    return out


def merge_k_lists(lists: Sequence[Optional[ListNode]]) -> Optional[ListNode]:
    """
    LeetCode #23 (Merge k Sorted Lists) — Min-Heap K-Way Merge.
    Uses a (node.val, list_index, node) tuple so ties never compare ListNode objects.

    Time Complexity:  O(N log k) where N = total nodes across all k sorted lists
    Space Complexity: O(k) for the active frontier heap
    """
    heap: List[Tuple[int, int, ListNode]] = []
    for idx, head in enumerate(lists):
        if head is not None:
            heapq.heappush(heap, (head.val, idx, head))

    dummy = ListNode()
    tail = dummy

    while heap:
        _, idx, node = heapq.heappop(heap)
        tail.next = node
        tail = node
        if node.next is not None:
            heapq.heappush(heap, (node.next.val, idx, node.next))

    tail.next = None
    return dummy.next


if __name__ == "__main__":
    print("Testing K-Way Sorted List Merge (LeetCode #23)...")

    sample = [
        build_linked_list([1, 4, 5]),
        build_linked_list([1, 3, 4]),
        build_linked_list([2, 6]),
        None,
    ]
    assert to_list(merge_k_lists(sample)) == [1, 1, 2, 3, 4, 4, 5, 6]
    assert merge_k_lists([]) is None
    assert merge_k_lists([None, None]) is None
    print("All assertions passed.")

    # Throughput benchmark: merge k=64 sorted shards totaling 128,000 events
    rng = random.Random(35)
    k = 64
    per_shard = 2_000
    raw_shards = [sorted(rng.randint(0, 1_000_000) for _ in range(per_shard)) for _ in range(k)]
    expected = sorted(v for shard in raw_shards for v in shard)
    linked_shards = [build_linked_list(shard) for shard in raw_shards]

    t0 = time.perf_counter()
    merged_head = merge_k_lists(linked_shards)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    merged_vals = to_list(merged_head)
    assert merged_vals == expected
    print(
        f"Benchmark: Merged {len(merged_vals):,} nodes across {k} sorted shards "
        f"in {elapsed_ms:.2f} ms."
    )