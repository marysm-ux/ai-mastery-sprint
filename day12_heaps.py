import heapq
import time
from typing import List


class OrderBookMedianTracker:
    """
    Maintains the running median of a continuous price stream using a Two-Heap
    architecture.
    Time Complexity: O(log n) per insertion, O(1) per median query.
    Space Complexity: O(n) to store all incoming ticks.
    """

    def __init__(self) -> None:
        # Python's heapq is a min-heap; negate values in `low` to simulate a max-heap
        self.low: List[float] = []
        self.high: List[float] = []

    def add_price(self, price: float) -> None:
        # 1. Push into max-heap (lower half)
        heapq.heappush(self.low, -price)

        # 2. Enforce ordering invariant: max(low) <= min(high)
        largest_low = -heapq.heappop(self.low)
        heapq.heappush(self.high, largest_low)

        # 3. Enforce size invariant: len(low) >= len(high) (diff at most 1)
        if len(self.high) > len(self.low):
            smallest_high = heapq.heappop(self.high)
            heapq.heappush(self.low, -smallest_high)

    def get_median(self) -> float:
        if not self.low:
            raise ValueError("No market ticks recorded yet.")
        if len(self.low) > len(self.high):
            return -self.low[0]
        return (-self.low[0] + self.high[0]) / 2.0


if __name__ == "__main__":
    tracker = OrderBookMedianTracker()
    sample_ticks = [100.0, 105.0, 102.0, 98.0, 110.0]

    print("Testing Two-Heap Streaming Median (LeetCode #295 Hard)...")
    for tick in sample_ticks:
        tracker.add_price(tick)
        print(f"Tick: ${tick:6.2f} -> Live Median: ${tracker.get_median():6.2f}")

    # Throughput benchmark: 100,000 streaming ticks
    bench_tracker = OrderBookMedianTracker()
    start = time.perf_counter()
    for i in range(100_000):
        bench_tracker.add_price(float((i * 37) % 500))
        _ = bench_tracker.get_median()
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"\nBenchmark: Processed 100,000 ticks + 100,000 O(1) median queries in {elapsed_ms:.2f} ms")