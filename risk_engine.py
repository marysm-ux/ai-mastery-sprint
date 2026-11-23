import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class MarketSnapshot:
    ticker: str
    currency_symbol: str
    current_price: float
    annualized_return: float
    annualized_volatility: float
    history_df: pd.DataFrame
    fetch_latency_ms: float


@dataclass
class SimulationMetrics:
    expected_price: float
    expected_roi_pct: float
    var_95_pct: float
    sharpe_ratio: float
    avg_max_drawdown_pct: float
    profit_probability_pct: float
    latency_ms: float


def fetch_market_snapshot(ticker: str, period: str = "1y") -> Optional[MarketSnapshot]:
    """Fetches historical daily closing prices and calibrates empirical GBM parameters."""
    start_time = time.perf_counter()
    symbol = ticker.strip().upper()
    if not symbol:
        return None

    hist = yf.Ticker(symbol).history(period=period)
    if hist.empty or "Close" not in hist.columns or len(hist) < 30:
        return None

    close_series = hist["Close"].dropna()
    close_prices = close_series.to_numpy(dtype=float)

    log_returns = np.diff(np.log(close_prices))
    mean_daily_log = float(np.mean(log_returns))
    std_daily_log = float(np.std(log_returns, ddof=1))

    annual_vol = std_daily_log * np.sqrt(252)
    annual_return = (mean_daily_log * 252) + (0.5 * (annual_vol ** 2))

    currency = "₹" if symbol.endswith((".NS", ".BO")) else "$"
    fetch_latency_ms = (time.perf_counter() - start_time) * 1000.0

    return MarketSnapshot(
        ticker=symbol,
        currency_symbol=currency,
        current_price=float(close_prices[-1]),
        annualized_return=annual_return,
        annualized_volatility=annual_vol,
        history_df=pd.DataFrame({"Historical Close": close_series}),
        fetch_latency_ms=fetch_latency_ms,
    )


class QuantRiskEngine:
    """Vectorized Geometric Brownian Motion (GBM) Monte Carlo risk engine."""

    TRADING_DAYS_PER_YEAR: int = 252
    RISK_FREE_RATE: float = 0.04

    @classmethod
    def run_monte_carlo(
        cls,
        initial_price: float,
        annual_return: float,
        annual_volatility: float,
        horizon_days: int,
        num_simulations: int,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, SimulationMetrics]:
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)

        dt = 1.0 / cls.TRADING_DAYS_PER_YEAR
        drift = (annual_return - 0.5 * (annual_volatility ** 2)) * dt
        shocks = annual_volatility * np.sqrt(dt) * rng.standard_normal((horizon_days, num_simulations))

        log_returns = drift + shocks
        cumulative_growth = np.exp(np.cumsum(log_returns, axis=0))
        start_row = np.full((1, num_simulations), initial_price)
        price_paths = np.vstack([start_row, initial_price * cumulative_growth])

        final_prices = price_paths[-1]
        expected_price = float(np.mean(final_prices))
        expected_roi_pct = ((expected_price / initial_price) - 1.0) * 100.0
        profit_probability_pct = float(np.mean(final_prices > initial_price) * 100.0)

        fifth_percentile_price = float(np.percentile(final_prices, 5))
        var_95_pct = ((fifth_percentile_price / initial_price) - 1.0) * 100.0

        daily_returns = np.diff(price_paths, axis=0) / price_paths[:-1]
        mean_daily = float(np.mean(daily_returns))
        std_daily = float(np.std(daily_returns))
        if std_daily > 0:
            sharpe_ratio = ((mean_daily * cls.TRADING_DAYS_PER_YEAR) - cls.RISK_FREE_RATE) / (
                std_daily * np.sqrt(cls.TRADING_DAYS_PER_YEAR)
            )
        else:
            sharpe_ratio = 0.0

        running_peaks = np.maximum.accumulate(price_paths, axis=0)
        drawdowns = (price_paths - running_peaks) / running_peaks
        avg_max_drawdown_pct = float(np.mean(np.min(drawdowns, axis=0)) * 100.0)

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        metrics = SimulationMetrics(
            expected_price=expected_price,
            expected_roi_pct=expected_roi_pct,
            var_95_pct=var_95_pct,
            sharpe_ratio=sharpe_ratio,
            avg_max_drawdown_pct=avg_max_drawdown_pct,
            profit_probability_pct=profit_probability_pct,
            latency_ms=latency_ms,
        )
        return price_paths, metrics