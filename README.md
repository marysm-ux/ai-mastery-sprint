# AI Engineering & Algorithmic Sprint

![CI Pipeline](https://github.com/marysm-ux/ai-mastery-sprint/actions/workflows/ci.yml/badge.svg)

## Live Cloud Demo
🚀 **Interact with the deployed AI model live in your browser:**  
https://marysm-ux-ai-mastery-sprint-day7-ui-x2sg6t.streamlit.app/

## Business Impact
This repository contains a high-performance Machine Learning pipeline, REST API, and interactive cloud web application designed to predict algorithmic trading profitability based on market volatility and trade volume.


## Technical Architecture
* **Quantitative Risk & Optimization Engine (`risk_engine.py`):** Decoupled, vectorized Geometric Brownian Motion (GBM), **Cholesky Correlated Multi-Asset Portfolio**, and pure-NumPy **Markowitz Mean-Variance Optimizer** (Simplex-Projected Gradient + Efficient Frontier) calibrated from live global & NSE market feeds (`yfinance`), computing Sharpe Ratio, 95% VaR, 95% CVaR, Maximum Drawdown (MDD), Diversification Benefit, and Max-Sharpe / Min-Volatility weights
* **Hardened Async Microservice (`risk_api.py`):** Production FastAPI backend exposing single-asset, custom stress, correlated portfolio (`/api/v1/simulate/portfolio`), and Markowitz optimization (`/api/v1/optimize/portfolio`) endpoints with Pydantic validation, bounded $O(1)$ TTL-LRU caching, bounded Token-Bucket rate limiting (`HTTP 429` + `Retry-After`), OWASP security headers, sanitized `X-Request-ID` tracing, structured JSON latency telemetry, `/health` readiness probes, and non-blocking `asyncio.to_thread` execution
* **Async Load Testing & Telemetry (`benchmark_load.py`):** Reproducible ASGI concurrency harness measuring throughput (req/sec), p50/p95/p99 tail latencies, sweep-line peak in-flight concurrency, and single-IP flood protection (`HTTP 429` with `/health` exemption)
* **Containerization & CI/CD (`Dockerfile`, `.github/workflows/ci.yml`):** Non-root `python:3.11-slim` Docker container with native `HEALTHCHECK`, backed by GitHub Actions CI running 17 automated `pytest` tests, DSA benchmarks, async load checks, and live container `/health` smoke tests on every push
* **Automated Verification (`test_risk_system.py`):** Deterministic 17-test `pytest` suite covering analytical GBM invariants, Cholesky diversification math, Markowitz dominance & simplex projection, LRU/TTL cache expiration, Token-Bucket throttling, OWASP security headers, Sweep-Line concurrency, and async load-test SLAs
* **Web UI (`day7_ui.py`):** Interactive Streamlit Cloud dashboard auto-deployed via GitHub `main` featuring live Efficient Frontier plotting and Markowitz strategy switching
* **Algorithmic Efficiency (18 Core Patterns):** $O(n)$ Sliding Window, Two-Pointers, Stacks, Monotonic Deques (LC #239); $O(\log n)$ Binary Search & Two-Heap Priority Queues (LC #295); $O(1)$ Hash Maps, Deques & LRU Cache (LC #146); $O(V + E)$ Topological Sort (LC #210); $O(1)$-Space State-Machine DP (LC #309); $O(\alpha(n))$ Disjoint Set Union (LC #684); $O(L)$ `__slots__` Prefix Trie (LC #208); $O((V + E) \log V)$ Dijkstra Shortest Path (LC #743); and $O(n \log n)$ Sweep-Line Peak Concurrency (LC #253).

## Performance & Load-Test Benchmarks
Verified via `python benchmark_load.py` (100 async requests, 16 concurrent workers, 1,000 Monte Carlo paths/request):

| Metric | Measured Result |
| :--- | :--- |
| **Throughput** | `[YOUR_RPS] req/sec` |
| **Median Latency (p50)** | `[YOUR_P50] ms` |
| **Tail Latency (p95 / p99)** | `[YOUR_P95] ms / [YOUR_P99] ms` |
| **Flood Protection (80 req vs 60-token bucket)** | `60 allowed (200) / 20 throttled (429)` |
| **Health Probe Under Flood (`/health`)** | `HTTP 200 OK (Exempt)` |

## Local Setup
1. Clone the repository: `git clone https://github.com/marysm-ux/ai-mastery-sprint.git`
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment and install dependencies: `pip install -r requirements.txt -r requirements-dev.txt`
4. Run the automated test suite: `pytest -v`
5. Run the Async Risk API (Swagger Docs at `/docs`): `uvicorn risk_api:app --reload`
6. Or run via Docker: `docker build -t quant-risk-api . && docker run -p 8000:8000 quant-risk-api`
7. Launch the local Web UI: `streamlit run day7_ui.py`