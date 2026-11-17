from collections import deque

class RecentCounter:
    def __init__(self):
        # A Deque (Double-Ended Queue) allows O(1) appends and O(1) pops from the front
        self.queue = deque()

    def ping(self, t: int) -> int:
        self.queue.append(t)
        
        # Remove timestamps older than 3000ms from the front in O(1) time
        while self.queue[0] < t - 3000:
            self.queue.popleft()
            
        return len(self.queue)

print("Testing O(1) FIFO Queue (Recent Trade Requests)...")
counter = RecentCounter()
print(f"Ping at 1ms    -> Active requests in 3000ms window: {counter.ping(1)} (Expected: 1)")
print(f"Ping at 100ms  -> Active requests in 3000ms window: {counter.ping(100)} (Expected: 2)")
print(f"Ping at 3001ms -> Active requests in 3000ms window: {counter.ping(3001)} (Expected: 3)")
print(f"Ping at 3002ms -> Active requests in 3000ms window: {counter.ping(3002)} (Expected: 3)")