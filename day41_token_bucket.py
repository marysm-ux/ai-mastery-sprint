import time
from collections import OrderedDict
from typing import Callable, Dict, Tuple


class LoggerRateLimiter:
    """
    LeetCode #359 (Logger Rate Limiter) — Cooldown Window Deduplicator.
    Time Complexity:  O(1) per should_print_message()
    Space Complexity: O(M) where M = distinct messages tracked
    """

    def __init__(self, cooldown_sec: int = 10) -> None:
        self._cooldown = cooldown_sec
        self._next_allowed: Dict[str, int] = {}

    def should_print_message(self, timestamp: int, message: str) -> bool:
        allowed_at = self._next_allowed.get(message, 0)
        if timestamp < allowed_at:
            return False
        self._next_allowed[message] = timestamp + self._cooldown
        return True


class BoundedTokenBucketLimiter:
    """
    API Gateway Token Bucket Rate Limiter with O(1) LRU Client Eviction.
    - Allows bursts up to `capacity` tokens and refills continuously at `refill_rate` tokens/sec.
    - Bounds memory to `max_clients` entries so spoofed client IPs cannot trigger OOM.

    Time Complexity:  O(1) per allow()
    Space Complexity: O(max_clients)
    """

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0 or refill_rate <= 0 or max_clients <= 0:
            raise ValueError("capacity, refill_rate, and max_clients must be positive")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.max_clients = max_clients
        self._clock = clock
        self._buckets: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()

    def allow(self, client_id: str, cost: float = 1.0) -> Tuple[bool, float, float]:
        """Returns (allowed, remaining_tokens, retry_after_sec)."""
        now = self._clock()
        entry = self._buckets.get(client_id)

        if entry is None:
            tokens = self.capacity
        else:
            prev_tokens, prev_ts = entry
            elapsed = max(0.0, now - prev_ts)
            tokens = min(self.capacity, prev_tokens + elapsed * self.refill_rate)
            self._buckets.move_to_end(client_id)

        if tokens >= cost:
            tokens -= cost
            self._buckets[client_id] = (tokens, now)
            if len(self._buckets) > self.max_clients:
                self._buckets.popitem(last=False)
            return True, round(tokens, 3), 0.0

        self._buckets[client_id] = (tokens, now)
        if len(self._buckets) > self.max_clients:
            self._buckets.popitem(last=False)
        retry_after = (cost - tokens) / self.refill_rate
        return False, round(tokens, 3), round(retry_after, 3)

    def active_clients(self) -> int:
        return len(self._buckets)


if __name__ == "__main__":
    print("Testing Logger Rate Limiter (LC #359) & Bounded Token Bucket Limiter...")

    logger = LoggerRateLimiter(cooldown_sec=10)
    assert logger.should_print_message(1, "foo") is True
    assert logger.should_print_message(2, "bar") is True
    assert logger.should_print_message(3, "foo") is False
    assert logger.should_print_message(11, "foo") is True

    # Deterministic virtual clock test for burst, deny, refill, and LRU cap
    now_box = [100.0]
    limiter = BoundedTokenBucketLimiter(
        capacity=3,
        refill_rate=1.0,
        max_clients=2,
        clock=lambda: now_box[0],
    )
    assert limiter.allow("c1")[0] is True
    assert limiter.allow("c1")[0] is True
    assert limiter.allow("c1")[0] is True
    ok, rem, retry = limiter.allow("c1")
    assert ok is False and rem == 0.0 and retry == 1.0

    now_box[0] += 1.5  # refills 1.5 tokens
    ok2, rem2, _ = limiter.allow("c1")
    assert ok2 is True and rem2 == 0.5

    # Verify LRU eviction caps state at max_clients=2
    limiter.allow("c2")
    limiter.allow("c3")
    assert limiter.active_clients() == 2
    print("All assertions passed.")

    # Throughput benchmark: 100,000 rate-limit checks across 1,000 clients
    bench_limiter = BoundedTokenBucketLimiter(capacity=100, refill_rate=50.0, max_clients=2_000)
    t0 = time.perf_counter()
    allowed_hits = sum(1 for i in range(100_000) if bench_limiter.allow(f"ip-{i % 1_000}")[0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert allowed_hits == 100_000
    print(f"Benchmark: 100,000 token-bucket checks in {elapsed_ms:.2f} ms (clients={bench_limiter.active_clients()}).")