import threading
import time
from collections import deque
from typing import Deque, Generic, List, TypeVar

T = TypeVar("T")


class BoundedBlockingQueue(Generic[T]):
    """
    LeetCode #1188 (Design Bounded Blocking Queue) — Condition-Variable Ring Buffer.
    Blocks producers when len(queue) == capacity and blocks consumers when empty.

    Time Complexity:  O(1) per enqueue() and dequeue()
    Space Complexity: O(capacity)
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._buf: Deque[T] = deque()
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)

    def enqueue(self, element: T) -> None:
        with self._not_full:
            while len(self._buf) >= self._capacity:
                self._not_full.wait()
            self._buf.append(element)
            self._not_empty.notify()

    def dequeue(self) -> T:
        with self._not_empty:
            while not self._buf:
                self._not_empty.wait()
            item = self._buf.popleft()
            self._not_full.notify()
            return item

    def size(self) -> int:
        with self._lock:
            return len(self._buf)


if __name__ == "__main__":
    print("Testing Thread-Safe Bounded Blocking Queue (LeetCode #1188)...")

    # 1. Verify blocking backpressure when queue hits capacity
    q: BoundedBlockingQueue[int] = BoundedBlockingQueue(capacity=2)
    q.enqueue(10)
    q.enqueue(20)
    assert q.size() == 2

    third_enqueued = threading.Event()

    def _blocked_producer() -> None:
        q.enqueue(30)
        third_enqueued.set()

    prod = threading.Thread(target=_blocked_producer)
    prod.start()
    time.sleep(0.05)
    assert not third_enqueued.is_set(), "Producer should block while queue is full"

    assert q.dequeue() == 10
    assert third_enqueued.wait(timeout=1.0), "Producer should unblock once a slot frees"
    prod.join()
    assert q.dequeue() == 20
    assert q.dequeue() == 30
    assert q.size() == 0

    # 2. Multi-producer / multi-consumer stress verification (4 producers x 4 consumers)
    total_items = 20_000
    num_producers = 4
    num_consumers = 4
    per_producer = total_items // num_producers

    stress_q: BoundedBlockingQueue[int] = BoundedBlockingQueue(capacity=32)
    consumed: List[int] = []
    consumed_lock = threading.Lock()

    def _producer_worker(worker_id: int) -> None:
        start = worker_id * per_producer
        for val in range(start, start + per_producer):
            stress_q.enqueue(val)

    def _consumer_worker() -> None:
        local_batch: List[int] = []
        while True:
            item = stress_q.dequeue()
            if item == -1:
                break
            local_batch.append(item)
        with consumed_lock:
            consumed.extend(local_batch)

    t0 = time.perf_counter()
    p_threads = [threading.Thread(target=_producer_worker, args=(i,)) for i in range(num_producers)]
    c_threads = [threading.Thread(target=_consumer_worker) for _ in range(num_consumers)]

    for t in c_threads:
        t.start()
    for t in p_threads:
        t.start()
    for t in p_threads:
        t.join()
    for _ in range(num_consumers):
        stress_q.enqueue(-1)  # poison-pill shutdown sentinels
    for t in c_threads:
        t.join()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(consumed) == total_items
    assert sum(consumed) == (total_items * (total_items - 1)) // 2
    assert stress_q.size() == 0
    print(
        f"All assertions passed. Transferred {total_items:,} items across "
        f"{num_producers}P/{num_consumers}C (capacity=32) in {elapsed_ms:.2f} ms."
    )