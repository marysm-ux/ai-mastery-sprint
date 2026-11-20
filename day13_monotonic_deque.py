from collections import deque
import time
from typing import List


def rolling_window_max(prices: List[float], window_size: int) -> List[float]:
    """
    Computes the rolling maximum price across every contiguous window of size k
    using a Monotonic Decreasing Deque.

    Time Complexity: O(n) — each index is appended once and popped at most once.
    Space Complexity: O(k) — deque holds at most `window_size` indices.
    """
    if not prices or window_size <= 0:
        return []
    if window_size == 1:
        return prices[:]

    dq: deque[int] = deque()
    maxima: List[float] = []

    for i, price in enumerate(prices):
        # 1. Evict index that has fallen outside the sliding window [i - k + 1, i]
        if dq and dq[0] <= i - window_size:
            dq.popleft()

        # 2. Maintain monotonic decreasing invariant by dropping dominated older ticks
        while dq and prices[dq[-1]] <= price:
            dq.pop()

        dq.append(i)

        # 3. Record window maximum once the first full window is populated
        if i >= window_size - 1:
            maxima.append(prices[dq[0]])

    return maxima


if __name__ == "__main__":
    sample_prices = [1.0, 3.0, -1.0, -3.0, 5.0, 3.0, 6.0, 7.0]
    k = 3
    output = rolling_window_max(sample_prices, k)

    print("Testing Monotonic Deque Sliding Window Maximum (LeetCode #239 Hard)...")
    print(f"Input:  {sample_prices}, k={k}")
    print(f"Output: {output}")
    assert output == [3.0, 3.0, 5.0, 5.0, 6.0, 7.0], "Output mismatch!"
    print("Assertion passed.")

    # Throughput benchmark: 100,000 ticks with a 1,000-tick rolling window
    n_ticks = 100_000
    bench_window = 1_000
    synthetic_stream = [float((i * 73) % 1000) for i in range(n_ticks)]

    start = time.perf_counter()
    _ = rolling_window_max(synthetic_stream, bench_window)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(
        f"\nBenchmark: Computed {n_ticks - bench_window + 1:,} rolling maxima "
        f"(window={bench_window}) in {elapsed_ms:.2f} ms"
    )