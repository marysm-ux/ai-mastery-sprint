import argparse
import asyncio
import time
from dataclasses import dataclass
from typing import List, Tuple

import httpx
import numpy as np

from day20_sweep_line_concurrency import max_concurrent_intervals
from risk_api import app, rate_limiter


@dataclass
class LoadBenchmarkReport:
    total_requests: int
    concurrency: int
    success_count: int
    error_count: int
    total_duration_sec: float
    throughput_rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    peak_in_flight: int


@dataclass
class FloodProtectionReport:
    burst_requests: int
    allowed_200: int
    throttled_429: int
    health_status_during_flood: int


def _build_async_client() -> httpx.AsyncClient:
    if hasattr(httpx, "ASGITransport"):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        )
    return httpx.AsyncClient(app=app, base_url="http://testserver")


async def run_throughput_benchmark(
    total_requests: int = 100,
    concurrency: int = 16,
    num_simulations: int = 1000,
) -> LoadBenchmarkReport:
    """Measures async throughput, p50/p95/p99 latency, and sweep-line peak concurrency."""
    orig_capacity = rate_limiter.capacity
    orig_refill = rate_limiter.refill_rate

    payload = {
        "initial_price": 100.0,
        "annual_return": 0.15,
        "annual_volatility": 0.25,
        "horizon_days": 90,
        "num_simulations": num_simulations,
        "seed": 42,
    }

    sem = asyncio.Semaphore(concurrency)
    latencies_ms: List[float] = []
    spans: List[Tuple[float, float]] = []
    status_codes: List[int] = []

    try:
        # Lift bucket ceiling for pure compute/ASGI throughput measurement
        rate_limiter.reset()
        rate_limiter.capacity = float(max(total_requests * 2, 1000))
        rate_limiter.refill_rate = 1000.0

        async with _build_async_client() as client:
            async def _worker(req_idx: int) -> None:
                async with sem:
                    t_start = time.perf_counter()
                    resp = await client.post(
                        "/api/v1/simulate/custom",
                        headers={"X-Request-ID": f"bench-{req_idx}"},
                        json=payload,
                    )
                    t_end = time.perf_counter()
                    latencies_ms.append((t_end - t_start) * 1000.0)
                    spans.append((t_start, t_end))
                    status_codes.append(resp.status_code)

            wall_start = time.perf_counter()
            await asyncio.gather(*(_worker(i) for i in range(total_requests)))
            wall_elapsed = max(time.perf_counter() - wall_start, 1e-6)
    finally:
        rate_limiter.capacity = orig_capacity
        rate_limiter.refill_rate = orig_refill
        rate_limiter.reset()

    arr = np.asarray(latencies_ms, dtype=float)
    success_count = sum(1 for code in status_codes if code == 200)
    error_count = total_requests - success_count

    return LoadBenchmarkReport(
        total_requests=total_requests,
        concurrency=concurrency,
        success_count=success_count,
        error_count=error_count,
        total_duration_sec=wall_elapsed,
        throughput_rps=total_requests / wall_elapsed,
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        peak_in_flight=max_concurrent_intervals(spans),
    )


async def run_flood_protection_check(
    bucket_capacity: int = 60,
    burst_requests: int = 80,
) -> FloodProtectionReport:
    """Verifies HTTP 429 throttling under burst load while /health stays 200 OK."""
    orig_capacity = rate_limiter.capacity
    orig_refill = rate_limiter.refill_rate

    payload = {
        "initial_price": 100.0,
        "annual_return": 0.10,
        "annual_volatility": 0.20,
        "horizon_days": 30,
        "num_simulations": 200,
        "seed": 42,
    }

    try:
        rate_limiter.reset()
        rate_limiter.capacity = float(bucket_capacity)
        rate_limiter.refill_rate = 0.0

        async with _build_async_client() as client:
            responses = await asyncio.gather(
                *(client.post("/api/v1/simulate/custom", json=payload) for _ in range(burst_requests))
            )
            health_resp = await client.get("/health")
    finally:
        rate_limiter.capacity = orig_capacity
        rate_limiter.refill_rate = orig_refill
        rate_limiter.reset()

    allowed = sum(1 for r in responses if r.status_code == 200)
    throttled = sum(1 for r in responses if r.status_code == 429)

    return FloodProtectionReport(
        burst_requests=burst_requests,
        allowed_200=allowed,
        throttled_429=throttled,
        health_status_during_flood=health_resp.status_code,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Async load-test & flood-resilience harness for Quant Risk API.")
    parser.add_argument("--requests", type=int, default=100, help="Total requests for throughput test.")
    parser.add_argument("--concurrency", type=int, default=16, help="Max concurrent in-flight tasks.")
    parser.add_argument("--sims", type=int, default=1000, help="Monte Carlo paths per request.")
    args = parser.parse_args()

    load_rep = asyncio.run(
        run_throughput_benchmark(
            total_requests=args.requests,
            concurrency=args.concurrency,
            num_simulations=args.sims,
        )
    )
    flood_rep = asyncio.run(run_flood_protection_check(bucket_capacity=60, burst_requests=80))

    print("\n=== Quant Risk API Async Load-Test Telemetry ===")
    print(f"Workload       : {load_rep.total_requests} requests @ concurrency={load_rep.concurrency} ({args.sims} MC paths/req)")
    print(f"Success / Err  : {load_rep.success_count} OK / {load_rep.error_count} Err")
    print(f"Total Elapsed  : {load_rep.total_duration_sec:.3f} s")
    print(f"Throughput     : {load_rep.throughput_rps:.2f} req/sec")
    print(f"Latency p50    : {load_rep.p50_ms:.2f} ms")
    print(f"Latency p95    : {load_rep.p95_ms:.2f} ms")
    print(f"Latency p99    : {load_rep.p99_ms:.2f} ms")
    print(f"Peak In-Flight : {load_rep.peak_in_flight} concurrent requests (Sweep-Line verified)")
    print("\n=== Flood Resilience & /health Exemption ===")
    print(f"Burst Sent     : {flood_rep.burst_requests} requests against 60-token bucket")
    print(f"Allowed (200)  : {flood_rep.allowed_200}")
    print(f"Throttled (429): {flood_rep.throttled_429}")
    print(f"/health Status : HTTP {flood_rep.health_status_during_flood}")

    assert load_rep.error_count == 0, "Unexpected errors during throughput benchmark"
    assert flood_rep.allowed_200 == 60, f"Expected 60 allowed requests, got {flood_rep.allowed_200}"
    assert flood_rep.throttled_429 == 20, f"Expected 20 throttled requests, got {flood_rep.throttled_429}"
    assert flood_rep.health_status_during_flood == 200, "/health probe must bypass rate limiter"


if __name__ == "__main__":
    main()