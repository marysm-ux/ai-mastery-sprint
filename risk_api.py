import asyncio
import time
from collections import OrderedDict
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from risk_engine import (
    MarketSnapshot,
    PortfolioSnapshot,
    QuantRiskEngine,
    fetch_market_snapshot,
    fetch_portfolio_snapshot,
)


class MarketTTLCache:
    """Bounded O(1) LRU cache with Time-To-Live (TTL) expiration."""

    def __init__(self, max_size: int = 128, ttl_seconds: float = 3600.0) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[Tuple[Any, ...], Tuple[float, Any]] = OrderedDict()

    def get(self, key: Tuple[Any, ...]) -> Optional[Any]:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, snapshot = item
        if time.monotonic() > expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return snapshot

    def set(self, key: Tuple[Any, ...], snapshot: Any) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self.max_size:
            self._store.popitem(last=False)
        self._store[key] = (time.monotonic() + self.ttl_seconds, snapshot)

    def __len__(self) -> int:
        return len(self._store)


class TickerSimulationRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=20, examples=["NVDA", "RELIANCE.NS"])
    lookback: Literal["6mo", "1y", "2y"] = "1y"
    horizon_days: int = Field(default=90, ge=5, le=252)
    num_simulations: int = Field(default=1000, ge=100, le=10000)
    seed: Optional[int] = Field(default=42)


class CustomSimulationRequest(BaseModel):
    initial_price: float = Field(default=100.0, gt=0.0)
    annual_return: float = Field(default=0.15, ge=-1.0, le=5.0)
    annual_volatility: float = Field(default=0.25, gt=0.0, le=3.0)
    horizon_days: int = Field(default=90, ge=5, le=252)
    num_simulations: int = Field(default=1000, ge=100, le=10000)
    seed: Optional[int] = Field(default=42)


class PortfolioSimulationRequest(BaseModel):
    tickers: List[str] = Field(..., min_length=2, max_length=10, examples=[["NVDA", "AAPL", "MSFT"]])
    weights: Optional[List[float]] = Field(default=None, examples=[[0.4, 0.3, 0.3]])
    initial_capital: float = Field(default=10000.0, gt=0.0)
    lookback: Literal["6mo", "1y", "2y"] = "1y"
    horizon_days: int = Field(default=90, ge=5, le=252)
    num_simulations: int = Field(default=1000, ge=100, le=10000)
    seed: Optional[int] = Field(default=42)


class SimulationResponse(BaseModel):
    asset: str
    currency: str
    spot_price: float
    annualized_return: float
    annualized_volatility: float
    cache_hit: bool
    expected_price: float
    expected_roi_pct: float
    var_95_pct: float
    sharpe_ratio: float
    avg_max_drawdown_pct: float
    profit_probability_pct: float
    terminal_p5: float
    terminal_p50: float
    terminal_p95: float
    compute_latency_ms: float


class PortfolioSimulationResponse(BaseModel):
    tickers: List[str]
    weights: List[float]
    currency: str
    initial_capital: float
    cache_hit: bool
    expected_value: float
    expected_roi_pct: float
    var_95_pct: float
    cvar_95_pct: float
    sharpe_ratio: float
    avg_max_drawdown_pct: float
    profit_probability_pct: float
    portfolio_annual_vol_pct: float
    diversification_benefit_pct: float
    correlation_matrix: List[List[float]]
    terminal_p5: float
    terminal_p50: float
    terminal_p95: float
    compute_latency_ms: float


app = FastAPI(
    title="Quantitative Risk Engine API",
    description="Async microservice exposing single-asset & Cholesky correlated portfolio GBM risk simulations.",
    version="1.1.0",
)

market_cache = MarketTTLCache(max_size=128, ttl_seconds=3600.0)
portfolio_cache = MarketTTLCache(max_size=64, ttl_seconds=3600.0)


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "service": "quant-risk-engine",
        "cached_tickers": len(market_cache),
        "cached_portfolios": len(portfolio_cache),
    }


@app.post("/api/v1/simulate/ticker", response_model=SimulationResponse)
async def simulate_live_ticker(req: TickerSimulationRequest) -> SimulationResponse:
    symbol = req.ticker.strip().upper()
    cache_key = (symbol, req.lookback)

    snapshot: Optional[MarketSnapshot] = market_cache.get(cache_key)
    cache_hit = snapshot is not None

    if snapshot is None:
        snapshot = await asyncio.to_thread(fetch_market_snapshot, symbol, req.lookback)
        if snapshot is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unable to fetch sufficient market data for ticker '{symbol}'.",
            )
        market_cache.set(cache_key, snapshot)

    paths, metrics = await asyncio.to_thread(
        QuantRiskEngine.run_monte_carlo,
        snapshot.current_price,
        snapshot.annualized_return,
        snapshot.annualized_volatility,
        req.horizon_days,
        req.num_simulations,
        req.seed,
    )

    final_prices = paths[-1]
    return SimulationResponse(
        asset=snapshot.ticker,
        currency=snapshot.currency_symbol,
        spot_price=round(snapshot.current_price, 4),
        annualized_return=round(snapshot.annualized_return, 6),
        annualized_volatility=round(snapshot.annualized_volatility, 6),
        cache_hit=cache_hit,
        expected_price=round(metrics.expected_price, 4),
        expected_roi_pct=round(metrics.expected_roi_pct, 4),
        var_95_pct=round(metrics.var_95_pct, 4),
        sharpe_ratio=round(metrics.sharpe_ratio, 4),
        avg_max_drawdown_pct=round(metrics.avg_max_drawdown_pct, 4),
        profit_probability_pct=round(metrics.profit_probability_pct, 4),
        terminal_p5=round(float(np.percentile(final_prices, 5)), 4),
        terminal_p50=round(float(np.percentile(final_prices, 50)), 4),
        terminal_p95=round(float(np.percentile(final_prices, 95)), 4),
        compute_latency_ms=round(metrics.latency_ms, 4),
    )


@app.post("/api/v1/simulate/custom", response_model=SimulationResponse)
async def simulate_custom_scenario(req: CustomSimulationRequest) -> SimulationResponse:
    paths, metrics = await asyncio.to_thread(
        QuantRiskEngine.run_monte_carlo,
        req.initial_price,
        req.annual_return,
        req.annual_volatility,
        req.horizon_days,
        req.num_simulations,
        req.seed,
    )

    final_prices = paths[-1]
    return SimulationResponse(
        asset="CUSTOM_SCENARIO",
        currency="$",
        spot_price=round(req.initial_price, 4),
        annualized_return=round(req.annual_return, 6),
        annualized_volatility=round(req.annual_volatility, 6),
        cache_hit=False,
        expected_price=round(metrics.expected_price, 4),
        expected_roi_pct=round(metrics.expected_roi_pct, 4),
        var_95_pct=round(metrics.var_95_pct, 4),
        sharpe_ratio=round(metrics.sharpe_ratio, 4),
        avg_max_drawdown_pct=round(metrics.avg_max_drawdown_pct, 4),
        profit_probability_pct=round(metrics.profit_probability_pct, 4),
        terminal_p5=round(float(np.percentile(final_prices, 5)), 4),
        terminal_p50=round(float(np.percentile(final_prices, 50)), 4),
        terminal_p95=round(float(np.percentile(final_prices, 95)), 4),
        compute_latency_ms=round(metrics.latency_ms, 4),
    )


@app.post("/api/v1/simulate/portfolio", response_model=PortfolioSimulationResponse)
async def simulate_correlated_portfolio(req: PortfolioSimulationRequest) -> PortfolioSimulationResponse:
    cleaned_tickers = [t.strip().upper() for t in req.tickers if t.strip()]
    if len(set(cleaned_tickers)) < 2 or len(cleaned_tickers) != len(set(cleaned_tickers)):
        raise HTTPException(status_code=422, detail="Provide at least 2 unique non-empty tickers.")

    if req.weights is None:
        weights = [1.0 / len(cleaned_tickers)] * len(cleaned_tickers)
    else:
        if len(req.weights) != len(cleaned_tickers):
            raise HTTPException(status_code=422, detail="Length of weights must match length of tickers.")
        if any(w < 0 for w in req.weights) or not np.isclose(sum(req.weights), 1.0, atol=1e-4):
            raise HTTPException(status_code=422, detail="Weights must be non-negative and sum to 1.0.")
        weights = req.weights

    cache_key = (tuple(cleaned_tickers), req.lookback)
    snapshot: Optional[PortfolioSnapshot] = portfolio_cache.get(cache_key)
    cache_hit = snapshot is not None

    if snapshot is None:
        snapshot = await asyncio.to_thread(fetch_portfolio_snapshot, cleaned_tickers, req.lookback)
        if snapshot is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unable to fetch aligned market history for portfolio {cleaned_tickers}.",
            )
        portfolio_cache.set(cache_key, snapshot)

    paths, metrics = await asyncio.to_thread(
        QuantRiskEngine.run_portfolio_monte_carlo,
        req.initial_capital,
        weights,
        snapshot.annualized_returns,
        snapshot.annualized_volatilities,
        snapshot.correlation_matrix,
        req.horizon_days,
        req.num_simulations,
        req.seed,
    )

    final_values = paths[-1]
    return PortfolioSimulationResponse(
        tickers=snapshot.tickers,
        weights=[round(w, 4) for w in weights],
        currency=snapshot.currency_symbol,
        initial_capital=round(req.initial_capital, 4),
        cache_hit=cache_hit,
        expected_value=round(metrics.expected_value, 4),
        expected_roi_pct=round(metrics.expected_roi_pct, 4),
        var_95_pct=round(metrics.var_95_pct, 4),
        cvar_95_pct=round(metrics.cvar_95_pct, 4),
        sharpe_ratio=round(metrics.sharpe_ratio, 4),
        avg_max_drawdown_pct=round(metrics.avg_max_drawdown_pct, 4),
        profit_probability_pct=round(metrics.profit_probability_pct, 4),
        portfolio_annual_vol_pct=round(metrics.portfolio_annual_vol_pct, 4),
        diversification_benefit_pct=round(metrics.diversification_benefit_pct, 4),
        correlation_matrix=[[round(float(val), 4) for val in row] for row in snapshot.correlation_matrix],
        terminal_p5=round(float(np.percentile(final_values, 5)), 4),
        terminal_p50=round(float(np.percentile(final_values, 50)), 4),
        terminal_p95=round(float(np.percentile(final_values, 95)), 4),
        compute_latency_ms=round(metrics.latency_ms, 4),
    )