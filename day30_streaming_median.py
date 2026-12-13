import heapq
import random
import statistics
import time
from typing import List


class MedianFinder:
    """
    LeetCode #295 (Find Median from Data Stream) — Dual-Heap Architecture.
    - _low:  max-heap (stored as negated floats) holding the smaller half
    - _high: min-heap holding the larger half

    Invariants after every add_num():
      1. len(_low) == len(_high) OR len(_low) == len(_high) + 1
      2. Every element in _low <= every element in _high

    Time Complexity:  O(log n) per add_num(), O(1) per find_median()
    Space Complexity: O(n)
    """

    def __init__(self) -> None:
        self._low: List[float] = []
        self._high: List[float] = []

    def add_num(self, num: float) -> None:
        # Push to max-heap _low, then move its largest item to min-heap _high
        heapq.heappush(self._low, -float(num))
        heapq.heappush(self._high, -heapq.heappop(self._low))

        # Rebalance so _low has equal size or 1 extra element
        if len(self._high) > len(self._low):
            heapq.heappush(self._low, -heapq.heappop(self._high))

    def find_median(self) -> float:
        if not self._low:
            raise ValueError("Cannot compute median of an empty stream.")
        if len(self._low) > len(self._high):
            return -self._low[0]
        return (-self._low[0] + self._high[0]) / 2.0

    def __len__(self) -> int:
        return len(self._low) + len(self._high)


if __name__ == "__main__":
    print("Testing Dual-Heap Streaming Median (LeetCode #295)...")

    mf = MedianFinder()
    mf.add_num(1)
    assert mf.find_median() == 1.0
    mf.add_num(2)
    assert mf.find_median() == 1.5
    mf.add_num(3)
    assert mf.find_median() == 2.0

    # Randomized equivalence verification against statistics.median
    rng = random.Random(42)
    stream: List[float] = []
    mf_rand = MedianFinder()
    for _ in range(500):
        val = rng.uniform(-1000.0, 1000.0)
        stream.append(val)
        mf_rand.add_num(val)
        assert abs(mf_rand.find_median() - statistics.median(stream)) < 1e-9
    print("All assertions passed.")

    # Throughput benchmark: 100,000 streaming latency samples
    samples = [rng.uniform(1.0, 500.0) for _ in range(100_000)]
    bench = MedianFinder()
    t0 = time.perf_counter()
    last_med = 0.0
    for x in samples:
        bench.add_num(x)
        last_med = bench.find_median()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert abs(last_med - statistics.median(samples)) < 1e-9
    print(
        f"Benchmark: Streamed {len(samples):,} samples with live O(1) medians "
        f"(final median={last_med:.2f}) in {elapsed_ms:.2f} ms."
    )