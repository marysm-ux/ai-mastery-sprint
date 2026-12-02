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
* **Containerization & CI/CD (`Dockerfile`, `.github/workflows/ci.yml`):** Non-root `python:3.11-slim` Docker container with native `HEALTHCHECK`, backed by GitHub Actions CI running automated `pytest` verification and live container `/health` smoke tests on every push
* **Automated Verification (`test_risk_system.py`):** Deterministic 15-test `pytest` suite covering analytical GBM invariants, Cholesky diversification math, Markowitz dominance & simplex projection, LRU/TTL cache expiration, Token-Bucket throttling & memory bounds, security headers, and mocked FastAPI `TestClient` contract tests
* **Web UI (`day7_ui.py`):** Interactive Streamlit Cloud dashboard auto-deployed via GitHub `main` featuring live Efficient Frontier plotting and Markowitz strategy switching
* **Algorithmic Efficiency:** $O(n)$ Sliding Window, $O(n)$ Two-Pointers, $O(\log n)$ Binary Search, $O(1)$ Hash Sets & Hash Maps, $O(n)$ Stacks, $O(1)$ Deques, $O(\log n)$ Two-Heap Priority Queues (LC #295), $O(n)$ Monotonic Deques (LC #239), $O(1)$ LRU Cache (LC #146), $O(V + E)$ Graph Topological Sort (LC #210), $O(1)$-Space State-Machine Dynamic Programming (LC #309), $O(\alpha(n))$ Disjoint Set Union (LC #684), $O(L)$ Prefix Trees / Tries with `__slots__` (LC #208), and $O((V + E) \log V)$ Dijkstra Shortest Path (LC #743).

## Local Setup
1. Clone the repository: `git clone https://github.com/marysm-ux/ai-mastery-sprint.git`
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment and install dependencies: `pip install -r requirements.txt -r requirements-dev.txt`
4. Run the automated test suite: `pytest -v`
5. Run the Async Risk API (Swagger Docs at `/docs`): `uvicorn risk_api:app --reload`
6. Or run via Docker: `docker build -t quant-risk-api . && docker run -p 8000:8000 quant-risk-api`
7. Launch the local Web UI: `streamlit run day7_ui.py`