import random
import time
from typing import List, Sequence, Tuple


def merge_intervals(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    LeetCode #56 (Merge Intervals) — Sort + Linear Sweep.
    Merges all overlapping or touching half-open/closed intervals [start, end].

    Time Complexity:  O(n log n)
    Space Complexity: O(n)
    """
    if not intervals:
        return []

    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: List[Tuple[int, int]] = [ordered[0]]

    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged


def insert_interval(
    intervals: Sequence[Tuple[int, int]], new_interval: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """
    LeetCode #57 (Insert Interval) — Single-Pass O(n) Insertion into Sorted Disjoint Intervals.

    Time Complexity:  O(n)
    Space Complexity: O(n)
    """
    result: List[Tuple[int, int]] = []
    new_start, new_end = new_interval
    idx = 0
    n = len(intervals)

    # 1. All intervals strictly before new_interval
    while idx < n and intervals[idx][1] < new_start:
        result.append(intervals[idx])
        idx += 1

    # 2. Merge all intervals overlapping with new_interval
    while idx < n and intervals[idx][0] <= new_end:
        new_start = min(new_start, intervals[idx][0])
        new_end = max(new_end, intervals[idx][1])
        idx += 1
    result.append((new_start, new_end))

    # 3. Remaining intervals strictly after new_interval
    while idx < n:
        result.append(intervals[idx])
        idx += 1

    return result


if __name__ == "__main__":
    print("Testing Merge Intervals & Insert Interval (LC #56 / #57)...")

    assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [
        (1, 6),
        (8, 10),
        (15, 18),
    ]
    assert merge_intervals([(1, 4), (4, 5)]) == [(1, 5)]
    assert merge_intervals([(5, 10), (1, 12), (2, 4)]) == [(1, 12)]
    assert merge_intervals([]) == []

    assert insert_interval([(1, 3), (6, 9)], (2, 5)) == [(1, 5), (6, 9)]
    assert insert_interval([(1, 2), (3, 5), (6, 7), (8, 10), (12, 16)], (4, 8)) == [
        (1, 2),
        (3, 10),
        (12, 16),
    ]
    assert insert_interval([], (5, 7)) == [(5, 7)]
    print("All assertions passed.")

    # Throughput benchmark: merge 100,000 overlapping redaction spans
    rng = random.Random(38)
    spans = []
    for _ in range(100_000):
        s = rng.randint(0, 500_000)
        spans.append((s, s + rng.randint(5, 40)))

    t0 = time.perf_counter()
    collapsed = merge_intervals(spans)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Verify strict sorted & disjoint invariant
    for i in range(1, len(collapsed)):
        assert collapsed[i - 1][1] < collapsed[i][0]
    print(
        f"Benchmark: Merged {len(spans):,} spans into {len(collapsed):,} "
        f"disjoint spans in {elapsed_ms:.2f} ms."
    )