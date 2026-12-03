import math
from typing import List, Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import risk_api
from risk_api import (
    MarketTTLCache,
    TokenBucketRateLimiter,
    app,
    market_cache,
    portfolio_cache,
    rate_limiter,
)
from risk_engine import (
    MarketSnapshot,
    PortfolioSnapshot,
    QuantRiskEngine,
    _project_onto_simplex,
)


@pytest.fixture(autouse=True)
def clear_api_state() -> None:
    """Isolates every test by resetting caches and rate-limit buckets."""
    market_cache._store.clear()
    portfolio_cache._store.clear()
    rate_limiter.reset()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _build_dummy_snapshot(ticker: str = "NVDA", spot: float = 150.0) -> MarketSnapshot:
    dates = pd.date_range("2026-01-01", periods=30, freq="B")
    return MarketSnapshot(
        ticker=ticker,
        currency_symbol="₹" if ticker.endswith((".NS", ".BO")) else "$",
        current_price=spot,
        annualized_return=0.20,
        annualized_volatility=0.35,
        history_df=pd.DataFrame({"Historical Close": np.linspace(spot * 0.9, spot, 30)}, index=dates),
        fetch_latency_ms=12.5,
    )


def _build_dummy_portfolio_snapshot(tickers: List[str]) -> PortfolioSnapshot:
    dates = pd.date_range("2026-01-01", periods=30, freq="B")
    n = len(tickers)
    corr = np.full((n, n), 0.30)
    np.fill_diagonal(corr, 1.0)
    history = pd.DataFrame({t: np.linspace(100.0, 120.0, 30) for t in tickers}, index=dates)
    all_inr = all(t.endswith((".NS", ".BO")) for t in tickers)
    returns = [0.24 - (0.04 * i) for i in range(n)]
    vols = [0.22 + (0.05 * i) for i in range(n)]
    return PortfolioSnapshot(
        tickers=tickers,
        currency_symbol="₹" if all_inr else "$",
        spot_prices={t: 120.0 for t in tickers},
        annualized_returns=returns,
        annualized_volatilities=vols,
        correlation_matrix=corr,
        aligned_history_df=history,
        fetch_latency_ms=18.0,
    )


# ---------------------------------------------------------------------------
# 1. Single-Asset Quantitative Risk Engine Mathematical Invariants
# ---------------------------------------------------------------------------

def test_monte_carlo_shape_and_reproducibility() -> None:
    paths_a, metrics_a = QuantRiskEngine.run_monte_carlo(
        initial_price=100.0,
        annual_return=0.12,
        annual_volatility=0.25,
        horizon_days=60,
        num_simulations=500,
        seed=42,
    )
    paths_b, metrics_b = QuantRiskEngine.run_monte_carlo(
        initial_price=100.0,
        annual_return=0.12,
        annual_volatility=0.25,
        horizon_days=60,
        num_simulations=500,
        seed=42,
    )

    assert paths_a.shape == (61, 500)
    assert np.all(paths_a[0] == 100.0)
    assert np.array_equal(paths_a, paths_b)
    assert metrics_a.expected_price == metrics_b.expected_price
    assert metrics_a.avg_max_drawdown_pct <= 0.0
    assert 0.0 <= metrics_a.profit_probability_pct <= 100.0


def test_zero_volatility_matches_analytical_gbm_growth() -> None:
    initial_price = 200.0
    annual_return = 0.10
    horizon_days = 126

    paths, metrics = QuantRiskEngine.run_monte_carlo(
        initial_price=initial_price,
        annual_return=annual_return,
        annual_volatility=0.0,
        horizon_days=horizon_days,
        num_simulations=100,
        seed=7,
    )

    expected_analytical = initial_price * math.exp(annual_return * (horizon_days / 252.0))
    assert np.allclose(paths[-1], expected_analytical, rtol=1e-6)
    assert math.isclose(metrics.expected_price, expected_analytical, rel_tol=1e-6)
    assert math.isclose(metrics.avg_max_drawdown_pct, 0.0, abs_tol=1e-9)
    assert metrics.profit_probability_pct == 100.0


# ---------------------------------------------------------------------------
# 2. Cholesky Correlated Portfolio & Markowitz Optimization Invariants
# ---------------------------------------------------------------------------

def test_cholesky_portfolio_diversification_benefit() -> None:
    high_corr = np.array([[1.0, 0.95], [0.95, 1.0]])
    neg_corr = np.array([[1.0, -0.80], [-0.80, 1.0]])

    _, high_metrics = QuantRiskEngine.run_portfolio_monte_carlo(
        initial_capital=10_000.0,
        weights=[0.5, 0.5],
        annual_returns=[0.12, 0.12],
        annual_volatilities=[0.30, 0.30],
        correlation_matrix=high_corr,
        horizon_days=90,
        num_simulations=1500,
        seed=42,
    )
    _, hedged_metrics = QuantRiskEngine.run_portfolio_monte_carlo(
        initial_capital=10_000.0,
        weights=[0.5, 0.5],
        annual_returns=[0.12, 0.12],
        annual_volatilities=[0.30, 0.30],
        correlation_matrix=neg_corr,
        horizon_days=90,
        num_simulations=1500,
        seed=42,
    )

    assert hedged_metrics.portfolio_annual_vol_pct < high_metrics.portfolio_annual_vol_pct
    assert hedged_metrics.diversification_benefit_pct > high_metrics.diversification_benefit_pct
    assert hedged_metrics.cvar_95_pct <= hedged_metrics.var_95_pct
    assert high_metrics.cvar_95_pct <= high_metrics.var_95_pct
    assert hedged_metrics.var_95_pct > high_metrics.var_95_pct


def test_portfolio_invalid_weights_raises_value_error() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        QuantRiskEngine.run_portfolio_monte_carlo(
            initial_capital=10_000.0,
            weights=[0.7, 0.7],
            annual_returns=[0.1, 0.1],
            annual_volatilities=[0.2, 0.2],
            correlation_matrix=np.eye(2),
            horizon_days=30,
            num_simulations=100,
            seed=1,
        )


def test_simplex_projection_enforces_long_only_budget_constraint() -> None:
    for raw in (np.array([0.6, 0.6]), np.array([2.0, -1.0, 0.2]), np.array([-5.0, -2.0, -3.0])):
        proj = _project_onto_simplex(raw)
        assert np.all(proj >= 0.0)
        assert math.isclose(float(np.sum(proj)), 1.0, abs_tol=1e-9)


def test_markowitz_optimizer_dominates_equal_weight_baseline() -> None:
    # Asset 0: strong return, low vol | Asset 1: moderate | Asset 2: weak return, high vol
    returns = [0.25, 0.14, 0.06]
    vols = [0.18, 0.22, 0.45]
    corr = np.array(
        [
            [1.0, 0.20, 0.10],
            [0.20, 1.0, 0.15],
            [0.10, 0.15, 1.0],
        ]
    )

    opt = QuantRiskEngine.optimize_portfolio_weights(
        annual_returns=returns,
        annual_volatilities=vols,
        correlation_matrix=corr,
        num_samples=2000,
        seed=42,
    )

    # Budget and long-only constraints
    assert all(w >= 0.0 for w in opt.max_sharpe_weights)
    assert all(w >= 0.0 for w in opt.min_vol_weights)
    assert math.isclose(sum(opt.max_sharpe_weights), 1.0, abs_tol=1e-6)
    assert math.isclose(sum(opt.min_vol_weights), 1.0, abs_tol=1e-6)

    # Mathematical dominance invariants
    assert opt.max_sharpe_ratio >= opt.equal_weight_sharpe_ratio
    assert opt.min_vol_vol_pct <= opt.equal_weight_vol_pct
    assert opt.min_vol_vol_pct <= opt.max_sharpe_vol_pct + 1e-6
    # Highest risk-adjusted asset (Asset 0) must dominate weakest asset (Asset 2)
    assert opt.max_sharpe_weights[0] > opt.max_sharpe_weights[2]
    assert len(opt.frontier_vols_pct) == len(opt.frontier_returns_pct) > 50


# ---------------------------------------------------------------------------
# 3. Bounded O(1) TTL-LRU Cache & Token-Bucket Rate Limiter Unit Tests
# ---------------------------------------------------------------------------

def test_market_ttl_cache_lru_eviction_and_expiration(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_now = 1000.0
    monkeypatch.setattr(risk_api.time, "monotonic", lambda: fake_now)

    cache = MarketTTLCache(max_size=2, ttl_seconds=60.0)
    cache.set(("NVDA", "1y"), _build_dummy_snapshot("NVDA"))
    cache.set(("AAPL", "1y"), _build_dummy_snapshot("AAPL"))

    assert cache.get(("NVDA", "1y")) is not None

    cache.set(("MSFT", "1y"), _build_dummy_snapshot("MSFT"))
    assert cache.get(("AAPL", "1y")) is None
    assert cache.get(("NVDA", "1y")) is not None
    assert cache.get(("MSFT", "1y")) is not None

    fake_now += 61.0
    assert cache.get(("NVDA", "1y")) is None
    assert cache.get(("MSFT", "1y")) is None


def test_token_bucket_burst_refill_and_bounded_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_now = 500.0
    monkeypatch.setattr(risk_api.time, "monotonic", lambda: fake_now)

    limiter = TokenBucketRateLimiter(capacity=2.0, refill_rate=0.5, max_clients=2)

    ok1, rem1, _ = limiter.allow("10.0.0.1")
    ok2, rem2, _ = limiter.allow("10.0.0.1")
    ok3, rem3, retry3 = limiter.allow("10.0.0.1")

    assert (ok1, rem1) == (True, 1)
    assert (ok2, rem2) == (True, 0)
    assert ok3 is False and rem3 == 0 and math.isclose(retry3, 2.0, rel_tol=1e-6)

    fake_now += 2.0
    ok4, rem4, _ = limiter.allow("10.0.0.1")
    assert ok4 is True and rem4 == 0

    limiter.allow("10.0.0.2")
    limiter.allow("10.0.0.3")
    assert len(limiter) == 2


# ---------------------------------------------------------------------------
# 4. Async FastAPI Microservice Contract, Security & Throttling Tests
# ---------------------------------------------------------------------------

def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["service"] == "quant-risk-engine"
    assert payload["cached_tickers"] == 0
    assert payload["cached_portfolios"] == 0


def test_security_and_telemetry_headers_attached(client: TestClient) -> None:
    res = client.post(
        "/api/v1/simulate/custom",
        headers={"X-Request-ID": "trace-abc-123"},
        json={"initial_price": 100.0, "annual_return": 0.1, "annual_volatility": 0.2},
    )
    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == "trace-abc-123"
    assert float(res.headers["X-Process-Time-Ms"]) >= 0.0
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert res.headers["Cache-Control"] == "no-store"
    assert "X-RateLimit-Remaining" in res.headers

    bad_trace_res = client.get("/health", headers={"X-Request-ID": "evil<script>alert(1)</script>"})
    assert bad_trace_res.status_code == 200
    assert "<script>" not in bad_trace_res.headers["X-Request-ID"]


def test_api_enforces_429_rate_limit_and_exempts_health(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rate_limiter, "capacity", 2.0)
    monkeypatch.setattr(rate_limiter, "refill_rate", 0.0)

    payload = {"initial_price": 100.0, "annual_return": 0.1, "annual_volatility": 0.2}

    assert client.post("/api/v1/simulate/custom", json=payload).status_code == 200
    assert client.post("/api/v1/simulate/custom", json=payload).status_code == 200

    throttled = client.post("/api/v1/simulate/custom", json=payload)
    assert throttled.status_code == 429
    assert int(throttled.headers["Retry-After"]) >= 1
    assert throttled.headers["X-RateLimit-Remaining"] == "0"
    assert throttled.headers["X-Content-Type-Options"] == "nosniff"

    assert client.get("/health").status_code == 200


def test_custom_simulation_endpoint_and_validation(client: TestClient) -> None:
    valid_res = client.post(
        "/api/v1/simulate/custom",
        json={
            "initial_price": 100.0,
            "annual_return": 0.15,
            "annual_volatility": 0.25,
            "horizon_days": 90,
            "num_simulations": 500,
            "seed": 42,
        },
    )
    assert valid_res.status_code == 200
    body = valid_res.json()
    assert body["asset"] == "CUSTOM_SCENARIO"
    assert body["terminal_p5"] <= body["terminal_p50"] <= body["terminal_p95"]

    invalid_res = client.post(
        "/api/v1/simulate/custom",
        json={
            "initial_price": 100.0,
            "annual_return": 0.15,
            "annual_volatility": -0.25,
            "horizon_days": 90,
            "num_simulations": 500,
        },
    )
    assert invalid_res.status_code == 422


def test_ticker_endpoint_cache_interception_and_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_count = 0

    def mock_fetch(ticker: str, period: str = "1y") -> Optional[MarketSnapshot]:
        nonlocal call_count
        call_count += 1
        if ticker == "INVALID_TICKER":
            return None
        return _build_dummy_snapshot(ticker=ticker, spot=2500.0)

    monkeypatch.setattr(risk_api, "fetch_market_snapshot", mock_fetch)

    payload = {
        "ticker": "RELIANCE.NS",
        "lookback": "1y",
        "horizon_days": 60,
        "num_simulations": 500,
        "seed": 42,
    }

    res1 = client.post("/api/v1/simulate/ticker", json=payload)
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["cache_hit"] is False
    assert data1["currency"] == "₹"
    assert call_count == 1

    res2 = client.post("/api/v1/simulate/ticker", json=payload)
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["cache_hit"] is True
    assert data2["expected_price"] == data1["expected_price"]
    assert call_count == 1

    res_404 = client.post(
        "/api/v1/simulate/ticker",
        json={"ticker": "INVALID_TICKER", "lookback": "1y"},
    )
    assert res_404.status_code == 404


def test_portfolio_endpoint_mocked_cache_and_validation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_count = 0

    def mock_portfolio_fetch(tickers: List[str], period: str = "1y") -> Optional[PortfolioSnapshot]:
        nonlocal call_count
        call_count += 1
        return _build_dummy_portfolio_snapshot(tickers)

    monkeypatch.setattr(risk_api, "fetch_portfolio_snapshot", mock_portfolio_fetch)

    payload = {
        "tickers": ["NVDA", "AAPL", "MSFT"],
        "weights": [0.4, 0.3, 0.3],
        "initial_capital": 10000.0,
        "lookback": "1y",
        "horizon_days": 60,
        "num_simulations": 500,
        "seed": 42,
    }

    res1 = client.post("/api/v1/simulate/portfolio", json=payload)
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["cache_hit"] is False
    assert data1["cvar_95_pct"] <= data1["var_95_pct"]
    assert data1["diversification_benefit_pct"] > 0.0
    assert call_count == 1

    res2 = client.post("/api/v1/simulate/portfolio", json=payload)
    assert res2.status_code == 200
    assert res2.json()["cache_hit"] is True
    assert call_count == 1

    bad_res = client.post(
        "/api/v1/simulate/portfolio",
        json={"tickers": ["NVDA", "AAPL"], "weights": [0.8, 0.8]},
    )
    assert bad_res.status_code == 422


def test_optimize_portfolio_endpoint_cache_and_invariants(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    call_count = 0

    def mock_portfolio_fetch(tickers: List[str], period: str = "1y") -> Optional[PortfolioSnapshot]:
        nonlocal call_count
        call_count += 1
        if "BAD_TICKER" in tickers:
            return None
        return _build_dummy_portfolio_snapshot(tickers)

    monkeypatch.setattr(risk_api, "fetch_portfolio_snapshot", mock_portfolio_fetch)

    payload = {
        "tickers": ["NVDA", "AAPL", "MSFT"],
        "lookback": "1y",
        "num_samples": 1500,
        "seed": 42,
    }

    res1 = client.post("/api/v1/optimize/portfolio", json=payload)
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["cache_hit"] is False
    assert data1["max_sharpe_ratio"] >= data1["equal_weight_sharpe_ratio"]
    assert math.isclose(sum(data1["max_sharpe_weights"].values()), 1.0, abs_tol=1e-3)
    assert math.isclose(sum(data1["min_vol_weights"].values()), 1.0, abs_tol=1e-3)
    assert data1["frontier_points"] > 50
    assert call_count == 1

    # Second call reuses portfolio_cache
    res2 = client.post("/api/v1/optimize/portfolio", json=payload)
    assert res2.status_code == 200
    assert res2.json()["cache_hit"] is True
    assert call_count == 1

    # Duplicate tickers -> 422; unfetchable ticker -> 404
    assert client.post("/api/v1/optimize/portfolio", json={"tickers": ["NVDA", "NVDA"]}).status_code == 422
    assert client.post("/api/v1/optimize/portfolio", json={"tickers": ["NVDA", "BAD_TICKER"]}).status_code == 404

# ---------------------------------------------------------------------------
# 5. Sweep-Line Concurrency & Async Load-Testing Benchmarks
# ---------------------------------------------------------------------------

def test_sweep_line_peak_concurrency_invariants() -> None:
    from day20_sweep_line_concurrency import max_concurrent_intervals

    assert max_concurrent_intervals([(0.0, 10.0), (10.0, 20.0)]) == 1
    assert max_concurrent_intervals([(0.0, 10.0), (2.0, 8.0), (5.0, 12.0)]) == 3
    assert max_concurrent_intervals([(5.0, 5.0), (10.0, 2.0)]) == 0


def test_async_load_benchmark_sla_and_flood_protection() -> None:
    import asyncio
    from benchmark_load import run_flood_protection_check, run_throughput_benchmark

    load_report = asyncio.run(
        run_throughput_benchmark(total_requests=24, concurrency=6, num_simulations=250)
    )
    assert load_report.success_count == 24
    assert load_report.error_count == 0
    assert load_report.throughput_rps > 0.0
    assert 0.0 <= load_report.p50_ms <= load_report.p95_ms <= load_report.p99_ms
    assert 1 <= load_report.peak_in_flight <= 6

    flood_report = asyncio.run(run_flood_protection_check(bucket_capacity=10, burst_requests=15))
    assert flood_report.allowed_200 == 10
    assert flood_report.throttled_429 == 5
    assert flood_report.health_status_during_flood == 200