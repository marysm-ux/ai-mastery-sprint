import random
import time
from collections import deque
from typing import Deque, List, Sequence


def max_sliding_window(nums: Sequence[int], k: int) -> List[int]:
    """
    LeetCode #239 (Sliding Window Maximum) — Monotonic Decreasing Deque.
    Stores indices in strictly decreasing order of value so dq[0] is always the
    index of the maximum element in the current window of size k.

    Time Complexity:  O(n) — each index is pushed and popped at most once
    Space Complexity: O(k)
    """
    if not nums or k <= 0:
        return []
    if k == 1:
        return list(nums)

    dq: Deque[int] = deque()
    result: List[int] = []

    for idx, val in enumerate(nums):
        # Evict indices that have slid out of the [idx - k + 1, idx] window
        window_start = idx - k + 1
        while dq and dq[0] < window_start:
            dq.popleft()

        # Maintain decreasing order: smaller trailing values can never be window max
        while dq and nums[dq[-1]] <= val:
            dq.pop()

        dq.append(idx)
        if idx >= k - 1:
            result.append(nums[dq[0]])

    return result


class RollingPeakTracker:
    """
    Streaming O(1)-amortized rolling peak latency tracker over the last `window_size`
    sandbox executions using a monotonic decreasing deque.
    """

    def __init__(self, window_size: int) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._dq: Deque[tuple[int, float]] = deque()
        self._step = 0

    def record(self, latency_ms: float) -> float:
        idx = self._step
        self._step += 1

        expire_before = idx - self.window_size + 1
        while self._dq and self._dq[0][0] < expire_before:
            self._dq.popleft()
        while self._dq and self._dq[-1][1] <= latency_ms:
            self._dq.pop()

        self._dq.append((idx, latency_ms))
        return self._dq[0][1]

    @property
    def current_peak(self) -> float:
        return self._dq[0][1] if self._dq else 0.0


if __name__ == "__main__":
    print("Testing Sliding Window Maximum & Rolling Peak Tracker (LC #239)...")

    assert max_sliding_window([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
    assert max_sliding_window([1], 1) == [1]
    assert max_sliding_window([9, 8, 7, 6, 5], 2) == [9, 8, 7, 6]
    assert max_sliding_window([2, 2, 2, 2], 3) == [2, 2]

    # Randomized equivalence check against O(n * k) brute force
    rng = random.Random(31)
    sample = [rng.randint(-500, 500) for _ in range(300)]
    k = 17
    expected = [max(sample[i : i + k]) for i in range(len(sample) - k + 1)]
    assert max_sliding_window(sample, k) == expected

    tracker = RollingPeakTracker(window_size=3)
    peaks = [tracker.record(x) for x in [12.0, 45.0, 20.0, 18.0, 10.0]]
    assert peaks == [12.0, 45.0, 45.0, 45.0, 20.0]
    print("All assertions passed.")

    # Throughput benchmark: 200,000 samples with k = 1,000
    large = [rng.randint(0, 100_000) for _ in range(200_000)]
    t0 = time.perf_counter()
    out = max_sliding_window(large, 1_000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(out) == len(large) - 1_000 + 1
    print(f"Benchmark: Computed {len(out):,} sliding maxima (k=1,000) in {elapsed_ms:.2f} ms.")