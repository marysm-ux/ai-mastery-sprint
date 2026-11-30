import math
from typing import List, Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import risk_api
from risk_api import MarketTTLCache, app, market_cache, portfolio_cache
from risk_engine import MarketSnapshot, PortfolioSnapshot, QuantRiskEngine


@pytest.fixture(autouse=True)
def clear_api_cache() -> None:
    """Isolates every test by resetting shared in-memory API caches."""
    market_cache._store.clear()
    portfolio_cache._store.clear()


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
    corr = np.full((n, n), 0.35)
    np.fill_diagonal(corr, 1.0)
    history = pd.DataFrame({t: np.linspace(100.0, 120.0, 30) for t in tickers}, index=dates)
    all_inr = all(t.endswith((".NS", ".BO")) for t in tickers)
    return PortfolioSnapshot(
        tickers=tickers,
        currency_symbol="₹" if all_inr else "$",
        spot_prices={t: 120.0 for t in tickers},
        annualized_returns=[0.18] * n,
        annualized_volatilities=[0.30] * n,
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
# 2. Cholesky Correlated Multi-Asset Portfolio Invariants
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

    # Negatively correlated portfolio must have strictly lower vol and higher diversification benefit
    assert hedged_metrics.portfolio_annual_vol_pct < high_metrics.portfolio_annual_vol_pct
    assert hedged_metrics.diversification_benefit_pct > high_metrics.diversification_benefit_pct
    # Tail loss invariant: Expected Shortfall (CVaR) is always <= VaR
    assert hedged_metrics.cvar_95_pct <= hedged_metrics.var_95_pct
    assert high_metrics.cvar_95_pct <= high_metrics.var_95_pct
    # Hedged portfolio should suffer a smaller worst-case tail loss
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


# ---------------------------------------------------------------------------
# 3. Bounded O(1) TTL-LRU Cache Unit Tests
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


# ---------------------------------------------------------------------------
# 4. Async FastAPI Microservice Contract & Mocked Market Feed Tests
# ---------------------------------------------------------------------------

def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["service"] == "quant-risk-engine"
    assert payload["cached_tickers"] == 0
    assert payload["cached_portfolios"] == 0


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

    # Second call must hit portfolio cache
    res2 = client.post("/api/v1/simulate/portfolio", json=payload)
    assert res2.status_code == 200
    assert res2.json()["cache_hit"] is True
    assert call_count == 1

    # Bad weights (sum != 1.0) must return 422
    bad_res = client.post(
        "/api/v1/simulate/portfolio",
        json={"tickers": ["NVDA", "AAPL"], "weights": [0.8, 0.8]},
    )
    assert bad_res.status_code == 422