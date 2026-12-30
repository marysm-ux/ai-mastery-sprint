import random
import time
from typing import List, Sequence


def quickselect_kth_smallest(
    values: Sequence[float], k_index: int, seed: int = 40
) -> float:
    """
    Randomized 3-Way Quickselect (Dutch National Flag partition).
    Returns the element that would sit at sorted index `k_index` (0-indexed).
    3-way partitioning (< pivot, == pivot, > pivot) guarantees O(n) time even
    when inputs contain many duplicate values.

    Time Complexity:  O(n) expected, O(n^2) worst-case (negligible with random pivot)
    Space Complexity: O(n) for non-destructive copy (O(1) extra in-place)
    """
    if not (0 <= k_index < len(values)):
        raise IndexError(f"k_index {k_index} out of range for length {len(values)}")

    arr: List[float] = list(values)
    rng = random.Random(seed)
    left, right = 0, len(arr) - 1

    while left <= right:
        pivot = arr[rng.randint(left, right)]
        lt, i, gt = left, left, right

        while i <= gt:
            if arr[i] < pivot:
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif arr[i] > pivot:
                arr[i], arr[gt] = arr[gt], arr[i]
                gt -= 1
            else:
                i += 1

        if k_index < lt:
            right = lt - 1
        elif k_index > gt:
            left = gt + 1
        else:
            return arr[k_index]

    return arr[k_index]


def find_kth_largest(nums: Sequence[int], k: int) -> int:
    """LeetCode #215 (Kth Largest Element in an Array), 1-indexed k."""
    if not (1 <= k <= len(nums)):
        raise ValueError("k must be between 1 and len(nums)")
    return int(quickselect_kth_smallest(nums, len(nums) - k))


def select_percentile(values: Sequence[float], pct: float) -> float:
    """Computes exact nearest-rank percentile (0..100) in O(n) expected time."""
    if not values:
        return 0.0
    idx = min(len(values) - 1, max(0, int(round((pct / 100.0) * (len(values) - 1)))))
    return float(quickselect_kth_smallest(values, idx))


if __name__ == "__main__":
    print("Testing Randomized 3-Way Quickselect & Tail Percentiles (LC #215)...")

    assert find_kth_largest([3, 2, 1, 5, 6, 4], 2) == 5
    assert find_kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4
    assert find_kth_largest([7], 1) == 7

    # Heavy duplicate stress test (would degrade 2-way Quickselect to O(n^2))
    dups = [5] * 20_000 + [1, 9]
    assert find_kth_largest(dups, 1) == 9
    assert find_kth_largest(dups, 2) == 5
    assert find_kth_largest(dups, len(dups)) == 1

    # Verify exact match against sorted() for p50, p95, p99
    rng = random.Random(40)
    latencies = [round(rng.expovariate(1.5), 4) for _ in range(100_000)]

    t0 = time.perf_counter()
    p50 = select_percentile(latencies, 50.0)
    p95 = select_percentile(latencies, 95.0)
    p99 = select_percentile(latencies, 99.0)
    qs_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    ordered = sorted(latencies)
    sort_ms = (time.perf_counter() - t1) * 1000.0

    assert p50 == ordered[int(round(0.50 * (len(ordered) - 1)))]
    assert p95 == ordered[int(round(0.95 * (len(ordered) - 1)))]
    assert p99 == ordered[int(round(0.99 * (len(ordered) - 1)))]
    print("All assertions passed.")
    print(
        f"Benchmark (100,000 latencies): p50={p50:.3f} ms, p95={p95:.3f} ms, p99={p99:.3f} ms | "
        f"3x Quickselect={qs_ms:.2f} ms vs full sort={sort_ms:.2f} ms."
    )