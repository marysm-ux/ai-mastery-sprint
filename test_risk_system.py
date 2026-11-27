import math
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import risk_api
from risk_api import MarketTTLCache, app, market_cache
from risk_engine import MarketSnapshot, QuantRiskEngine


@pytest.fixture(autouse=True)
def clear_api_cache() -> None:
    """Isolates every test by resetting the shared in-memory API cache."""
    market_cache._store.clear()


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


# ---------------------------------------------------------------------------
# 1. Quantitative Risk Engine Mathematical Invariants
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
    horizon_days = 126  # Half a trading year (126 / 252 = 0.5)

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
# 2. Bounded O(1) TTL-LRU Cache Unit Tests
# ---------------------------------------------------------------------------

def test_market_ttl_cache_lru_eviction_and_expiration(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_now = 1000.0
    monkeypatch.setattr(risk_api.time, "monotonic", lambda: fake_now)

    cache = MarketTTLCache(max_size=2, ttl_seconds=60.0)
    cache.set(("NVDA", "1y"), _build_dummy_snapshot("NVDA"))
    cache.set(("AAPL", "1y"), _build_dummy_snapshot("AAPL"))

    # Touch NVDA so AAPL becomes the Least Recently Used key
    assert cache.get(("NVDA", "1y")) is not None

    # Adding a 3rd entry must evict AAPL, keeping NVDA and MSFT
    cache.set(("MSFT", "1y"), _build_dummy_snapshot("MSFT"))
    assert cache.get(("AAPL", "1y")) is None
    assert cache.get(("NVDA", "1y")) is not None
    assert cache.get(("MSFT", "1y")) is not None

    # Advance clock past TTL -> entries must expire cleanly
    fake_now += 61.0
    assert cache.get(("NVDA", "1y")) is None
    assert cache.get(("MSFT", "1y")) is None


# ---------------------------------------------------------------------------
# 3. Async FastAPI Microservice Contract & Mocked Market Feed Tests
# ---------------------------------------------------------------------------

def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["service"] == "quant-risk-engine"
    assert payload["cached_tickers"] == 0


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

    # Negative volatility must be rejected by Pydantic schema validation (422)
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

    # First call: cache miss -> calls external market fetcher once
    res1 = client.post("/api/v1/simulate/ticker", json=payload)
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["cache_hit"] is False
    assert data1["currency"] == "₹"
    assert call_count == 1

    # Second call: cache hit -> external fetcher must NOT be called again
    res2 = client.post("/api/v1/simulate/ticker", json=payload)
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["cache_hit"] is True
    assert data2["expected_price"] == data1["expected_price"]
    assert call_count == 1

    # Unknown ticker must return 404 Not Found
    res_404 = client.post(
        "/api/v1/simulate/ticker",
        json={"ticker": "INVALID_TICKER", "lookback": "1y"},
    )
    assert res_404.status_code == 404