import time
from collections import deque
from typing import Deque, Dict, List


class CircularHitCounter:
    """
    LeetCode #362 (Design Hit Counter) — Fixed-Size Circular Ring Buffer.
    Handles arbitrarily high hit rates in strictly O(1) time per hit and
    O(window_sec) bounded memory (default 300 seconds = 5 minutes).
    """

    def __init__(self, window_sec: int = 300) -> None:
        if window_sec <= 0:
            raise ValueError("window_sec must be positive")
        self.window_sec = window_sec
        self._times: List[int] = [0] * window_sec
        self._hits: List[int] = [0] * window_sec

    def hit(self, timestamp: int) -> None:
        idx = timestamp % self.window_sec
        if self._times[idx] != timestamp:
            self._times[idx] = timestamp
            self._hits[idx] = 1
        else:
            self._hits[idx] += 1

    def get_hits(self, timestamp: int) -> int:
        total = 0
        for i in range(self.window_sec):
            if timestamp - self._times[i] < self.window_sec:
                total += self._hits[i]
        return total


class ExactSlidingWindowLimiter:
    """
    Per-client exact sliding-window log rate limiter.
    Amortized O(1) per request; prevents boundary-burst spikes that fool fixed windows.
    """

    def __init__(self, max_requests: int, window_sec: float) -> None:
        if max_requests <= 0 or window_sec <= 0:
            raise ValueError("max_requests and window_sec must be positive")
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._logs: Dict[str, Deque[float]] = {}

    def allow(self, client_id: str, now: float) -> bool:
        bucket = self._logs.setdefault(client_id, deque())
        cutoff = now - self.window_sec
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


if __name__ == "__main__":
    print("Testing Circular Hit Counter (LC #362) & Exact Sliding-Window Rate Limiter...")

    # Classic LC #362 sequence
    counter = CircularHitCounter(window_sec=300)
    counter.hit(1)
    counter.hit(2)
    counter.hit(3)
    assert counter.get_hits(4) == 3
    counter.hit(300)
    assert counter.get_hits(300) == 4
    assert counter.get_hits(301) == 3  # timestamp=1 has expired

    # Exact sliding-window rate limiter prevents boundary burst
    limiter = ExactSlidingWindowLimiter(max_requests=3, window_sec=10.0)
    assert limiter.allow("client-a", 1.0) is True
    assert limiter.allow("client-a", 9.0) is True
    assert limiter.allow("client-a", 9.5) is True
    assert limiter.allow("client-a", 10.5) is False  # 3 hits still inside (0.5, 10.5]
    assert limiter.allow("client-b", 10.5) is True   # isolated per-client quota
    assert limiter.allow("client-a", 11.1) is True   # hit at 1.0 expired
    print("All assertions passed.")

    # Throughput benchmark: 200,000 hits in circular buffer
    bench = CircularHitCounter(window_sec=300)
    t0 = time.perf_counter()
    for i in range(1, 200_001):
        bench.hit(i // 50 + 1)
    recent = bench.get_hits(4_001)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert recent > 0
    print(f"Benchmark: Processed 200,000 ring-buffer hits (last 300s={recent:,}) in {elapsed_ms:.2f} ms.")