import time
from typing import List, Sequence, Tuple


def max_concurrent_intervals(intervals: Sequence[Tuple[float, float]]) -> int:
    """
    LeetCode #253 (Meeting Rooms II / Peak Concurrency Detection):
    Computes the maximum number of overlapping half-open intervals [start, end).

    Time Complexity: O(n log n) due to sorting 2n sweep-line boundary events.
    Space Complexity: O(n) to store start/end delta events.
    """
    events: List[Tuple[float, int]] = []
    for start, end in intervals:
        if end <= start:
            continue
        events.append((start, 1))
        events.append((end, -1))

    # Tuple sorting naturally places (t, -1) before (t, +1) so endings release
    # capacity before a new interval begins at the exact same timestamp.
    events.sort()

    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        if active > peak:
            peak = active
    return peak


if __name__ == "__main__":
    print("Testing Sweep-Line Peak Concurrency (LeetCode #253)...")

    assert max_concurrent_intervals([(0, 30), (5, 10), (15, 20)]) == 2
    assert max_concurrent_intervals([(7, 10), (2, 4)]) == 1
    assert max_concurrent_intervals([(0, 10), (10, 20), (20, 30)]) == 1
    assert max_concurrent_intervals([(1, 5), (2, 6), (3, 7), (4, 8)]) == 4
    assert max_concurrent_intervals([]) == 0
    print("All assertions passed.")

    # Throughput benchmark: 100,000 request spans across a simulated burst window
    n_spans = 100_000
    bench_spans = [(float(i % 500), float((i % 500) + (i % 17) + 1)) for i in range(n_spans)]

    t0 = time.perf_counter()
    peak_concurrency = max_concurrent_intervals(bench_spans)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert peak_concurrency > 0
    print(
        f"Benchmark: Swept {n_spans:,} intervals in {elapsed_ms:.2f} ms "
        f"(Peak Concurrency: {peak_concurrency:,})"
    )