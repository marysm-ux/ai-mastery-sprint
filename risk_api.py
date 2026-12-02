import asyncio
import json
import logging
import math
import re
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from risk_engine import (
    MarketSnapshot,
    PortfolioSnapshot,
    QuantRiskEngine,
    fetch_market_snapshot,
    fetch_portfolio_snapshot,
)

# Structured JSON logger for production observability
logger = logging.getLogger("quant_risk_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{1,64}$")

SECURITY_HEADERS: Dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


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


class TokenBucketRateLimiter:
    """
    Bounded O(1) per-client Token-Bucket rate limiter.
    Uses monotonic clocks for deterministic refill and LRU eviction on max_clients
    to protect against spoofed-IP memory exhaustion.
    """

    def __init__(
        self,
        capacity: float = 60.0,
        refill_rate: float = 1.0,
        max_clients: int = 10_000,
    ) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.max_clients = max_clients
        self._buckets: OrderedDict[str, Tuple[float, float]] = OrderedDict()

    def allow(self, client_id: str) -> Tuple[bool, int, float]:
        now = time.monotonic()
        entry = self._buckets.get(client_id)

        if entry is not None:
            tokens, last_refill = entry
            elapsed = max(0.0, now - last_refill)
            tokens = min(self.capacity, tokens + (elapsed * self.refill_rate))
            self._buckets.move_to_end(client_id)
        else:
            if len(self._buckets) >= self.max_clients:
                self._buckets.popitem(last=False)
            tokens = self.capacity

        if tokens >= 1.0:
            tokens -= 1.0
            self._buckets[client_id] = (tokens, now)
            return True, int(tokens), 0.0

        self._buckets[client_id] = (tokens, now)
        retry_after = (1.0 - tokens) / self.refill_rate if self.refill_rate > 0 else 60.0
        return False, 0, retry_after

    def reset(self) -> None:
        self._buckets.clear()

    def __len__(self) -> int:
        return len(self._buckets)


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


class PortfolioOptimizationRequest(BaseModel):
    tickers: List[str] = Field(..., min_length=2, max_length=10, examples=[["NVDA", "AAPL", "MSFT"]])
    lookback: Literal["6mo", "1y", "2y"] = "1y"
    num_samples: int = Field(default=4000, ge=500, le=20000)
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


class PortfolioOptimizationResponse(BaseModel):
    tickers: List[str]
    cache_hit: bool
    max_sharpe_weights: Dict[str, float]
    max_sharpe_return_pct: float
    max_sharpe_vol_pct: float
    max_sharpe_ratio: float
    min_vol_weights: Dict[str, float]
    min_vol_return_pct: float
    min_vol_vol_pct: float
    min_vol_sharpe_ratio: float
    equal_weight_sharpe_ratio: float
    sharpe_lift: float
    frontier_points: int
    compute_latency_ms: float


app = FastAPI(
    title="Quantitative Risk Engine API",
    description="Hardened async microservice exposing GBM simulations, Cholesky portfolios, and Markowitz optimization.",
    version="1.3.0",
)

market_cache = MarketTTLCache(max_size=128, ttl_seconds=3600.0)
portfolio_cache = MarketTTLCache(max_size=64, ttl_seconds=3600.0)
rate_limiter = TokenBucketRateLimiter(capacity=60.0, refill_rate=1.0, max_clients=10_000)


def _resolve_request_id(raw_id: Optional[str]) -> str:
    if raw_id and _SAFE_REQUEST_ID_RE.match(raw_id):
        return raw_id
    return uuid.uuid4().hex[:12]


@app.middleware("http")
async def security_and_telemetry_middleware(request: Request, call_next: Any) -> Response:
    start = time.perf_counter()
    request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
    client_ip = request.client.host if request.client else "unknown"
    path = request.url.path

    is_protected = path != "/health"
    remaining: Optional[int] = None

    if is_protected:
        allowed, remaining, retry_after = rate_limiter.allow(client_ip)
        if not allowed:
            duration_ms = (time.perf_counter() - start) * 1000.0
            headers = {
                **SECURITY_HEADERS,
                "X-Request-ID": request_id,
                "X-Process-Time-Ms": f"{duration_ms:.3f}",
                "X-RateLimit-Limit": str(int(rate_limiter.capacity)),
                "X-RateLimit-Remaining": "0",
                "Retry-After": str(max(1, math.ceil(retry_after))),
            }
            logger.warning(
                json.dumps(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "request_id": request_id,
                        "method": request.method,
                        "path": path,
                        "client_ip": client_ip,
                        "status_code": 429,
                        "rate_limited": True,
                        "duration_ms": round(duration_ms, 3),
                    }
                )
            )
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Retry after the specified interval."},
                headers=headers,
            )

    response: Response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000.0

    for header_name, header_val in SECURITY_HEADERS.items():
        response.headers[header_name] = header_val
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.3f}"

    if is_protected and remaining is not None:
        response.headers["X-RateLimit-Limit"] = str(int(rate_limiter.capacity))
        response.headers["X-RateLimit-Remaining"] = str(remaining)

    logger.info(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "client_ip": client_ip,
                "status_code": response.status_code,
                "rate_limited": False,
                "duration_ms": round(duration_ms, 3),
            }
        )
    )
    return response


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "service": "quant-risk-engine",
        "version": app.version,
        "cached_tickers": len(market_cache),
        "cached_portfolios": len(portfolio_cache),
        "active_rate_limit_buckets": len(rate_limiter),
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


@app.post("/api/v1/optimize/portfolio", response_model=PortfolioOptimizationResponse)
async def optimize_portfolio_allocation(req: PortfolioOptimizationRequest) -> PortfolioOptimizationResponse:
    cleaned_tickers = [t.strip().upper() for t in req.tickers if t.strip()]
    if len(set(cleaned_tickers)) < 2 or len(cleaned_tickers) != len(set(cleaned_tickers)):
        raise HTTPException(status_code=422, detail="Provide at least 2 unique non-empty tickers.")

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

    opt = await asyncio.to_thread(
        QuantRiskEngine.optimize_portfolio_weights,
        snapshot.annualized_returns,
        snapshot.annualized_volatilities,
        snapshot.correlation_matrix,
        req.num_samples,
        req.seed,
    )

    return PortfolioOptimizationResponse(
        tickers=snapshot.tickers,
        cache_hit=cache_hit,
        max_sharpe_weights={t: round(w, 4) for t, w in zip(snapshot.tickers, opt.max_sharpe_weights)},
        max_sharpe_return_pct=round(opt.max_sharpe_return_pct, 4),
        max_sharpe_vol_pct=round(opt.max_sharpe_vol_pct, 4),
        max_sharpe_ratio=round(opt.max_sharpe_ratio, 4),
        min_vol_weights={t: round(w, 4) for t, w in zip(snapshot.tickers, opt.min_vol_weights)},
        min_vol_return_pct=round(opt.min_vol_return_pct, 4),
        min_vol_vol_pct=round(opt.min_vol_vol_pct, 4),
        min_vol_sharpe_ratio=round(opt.min_vol_sharpe_ratio, 4),
        equal_weight_sharpe_ratio=round(opt.equal_weight_sharpe_ratio, 4),
        sharpe_lift=round(opt.sharpe_lift, 4),
        frontier_points=len(opt.frontier_vols_pct),
        compute_latency_ms=round(opt.latency_ms, 4),
    )