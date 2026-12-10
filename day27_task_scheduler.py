import heapq
import time
from collections import Counter, deque
from typing import Deque, List, Sequence, Tuple


def least_interval_math(tasks: Sequence[str], n: int) -> int:
    """
    LeetCode #621 (Task Scheduler) — Closed-Form Greedy Lower Bound.
    Time Complexity:  O(T)
    Space Complexity: O(K) where K <= 26 distinct task types.
    """
    if not tasks:
        return 0
    counts = Counter(tasks)
    max_freq = max(counts.values())
    max_count = sum(1 for freq in counts.values() if freq == max_freq)
    frame_slots = (max_freq - 1) * (n + 1) + max_count
    return max(len(tasks), frame_slots)


def schedule_tasks_heap(tasks: Sequence[str], n: int) -> Tuple[int, List[str]]:
    """
    Explicit max-heap + cooldown FIFO queue simulator.
    Always schedules the highest remaining frequency ready task to minimize idle time.
    Time Complexity:  O(T log K)
    Space Complexity: O(T + K) for the returned execution timeline.
    """
    if not tasks:
        return 0, []

    counts = Counter(tasks)
    # Python heapq is a min-heap; store (-remaining_count, task_label)
    ready_heap: List[Tuple[int, str]] = [(-freq, label) for label, freq in counts.items()]
    heapq.heapify(ready_heap)

    # Queue entries: (ready_tick, negative_remaining_count, task_label)
    cooldown: Deque[Tuple[int, int, str]] = deque()
    timeline: List[str] = []
    tick = 0

    while ready_heap or cooldown:
        while cooldown and cooldown[0][0] <= tick:
            _, neg_cnt, label = cooldown.popleft()
            heapq.heappush(ready_heap, (neg_cnt, label))

        if ready_heap:
            neg_cnt, label = heapq.heappop(ready_heap)
            timeline.append(label)
            next_cnt = neg_cnt + 1  # closer to 0
            if next_cnt < 0:
                cooldown.append((tick + n + 1, next_cnt, label))
        else:
            timeline.append("IDLE")

        tick += 1

    return tick, timeline


def verify_cooldown_invariant(timeline: Sequence[str], n: int) -> bool:
    last_seen = {}
    for idx, label in enumerate(timeline):
        if label == "IDLE":
            continue
        if label in last_seen and (idx - last_seen[label] - 1) < n:
            return False
        last_seen[label] = idx
    return True


if __name__ == "__main__":
    print("Testing Task Scheduler — Greedy Math & Max-Heap Simulator (LC #621)...")

    cases = [
        (["A", "A", "A", "B", "B", "B"], 2, 8),
        (["A", "C", "A", "B", "D", "B"], 1, 6),
        (["A", "A", "A", "B", "B", "B"], 3, 10),
        (["A", "A", "A", "B", "B", "B"], 0, 6),
        (["A"], 5, 1),
    ]
    for task_list, gap, expected in cases:
        math_ans = least_interval_math(task_list, gap)
        sim_ans, trace = schedule_tasks_heap(task_list, gap)
        assert math_ans == expected, f"Math mismatch: {math_ans} != {expected}"
        assert sim_ans == expected, f"Sim mismatch: {sim_ans} != {expected}"
        assert verify_cooldown_invariant(trace, gap), f"Cooldown violated in {trace}"
    print("All assertions passed.")

    # Throughput benchmark on 100,000 tasks across 26 buckets
    workload = [chr(ord("A") + (i % 26)) for i in range(100_000)] + ["A"] * 5_000
    t0 = time.perf_counter()
    min_ticks = least_interval_math(workload, 3)
    math_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sim_ticks, _ = schedule_tasks_heap(workload, 3)
    sim_ms = (time.perf_counter() - t1) * 1000.0

    assert min_ticks == sim_ticks
    print(
        f"Benchmark ({len(workload):,} tasks, n=3): total ticks={min_ticks:,} | "
        f"O(T) math={math_ms:.2f} ms | heap sim={sim_ms:.2f} ms."
    )