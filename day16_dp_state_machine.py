import math
import time
from typing import List


def max_profit_with_cooldown(prices: List[float]) -> float:
    """
    Computes maximum trading profit with unlimited transactions and a mandatory
    1-day cooldown after each sale using State-Machine Dynamic Programming.

    Time Complexity: O(n) single pass over price ticks.
    Space Complexity: O(1) auxiliary memory (rolling state registers).
    """
    if len(prices) < 2:
        return 0.0

    hold: float = -math.inf
    sold: float = -math.inf
    rest: float = 0.0

    for price in prices:
        prev_hold, prev_sold, prev_rest = hold, sold, rest
        hold = max(prev_hold, prev_rest - price)
        sold = prev_hold + price
        rest = max(prev_rest, prev_sold)

    return max(sold, rest)


if __name__ == "__main__":
    print("Testing O(1)-Space State-Machine DP (LeetCode #309)...")

    # Case 1: Buy @ 1, Sell @ 2, Cooldown @ 3, Buy @ 0, Sell @ 2 -> Profit = 3.0
    assert max_profit_with_cooldown([1.0, 2.0, 3.0, 0.0, 2.0]) == 3.0
    # Case 2: Monotonically falling market -> Profit = 0.0
    assert max_profit_with_cooldown([10.0, 8.0, 5.0, 2.0, 1.0]) == 0.0
    # Case 3: Single tick -> Profit = 0.0
    assert max_profit_with_cooldown([100.0]) == 0.0
    print("All assertions passed.")

    # Throughput benchmark: 1,000,000 market ticks
    n_ticks = 1_000_000
    synthetic_prices = [100.0 + float((i * 17) % 50) for i in range(n_ticks)]

    start = time.perf_counter()
    profit = max_profit_with_cooldown(synthetic_prices)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(
        f"Benchmark: Evaluated {n_ticks:,} ticks in {elapsed_ms:.2f} ms "
        f"(Max Cooldown Profit: ${profit:,.2f})"
    )