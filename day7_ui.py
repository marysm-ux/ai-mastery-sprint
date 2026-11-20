import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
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


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_data(ticker: str, period: str = "1y") -> Optional[MarketSnapshot]:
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

    # Empirical daily log returns
    log_returns = np.diff(np.log(close_prices))
    mean_daily_log = float(np.mean(log_returns))
    std_daily_log = float(np.std(log_returns, ddof=1))

    # Annualize volatility and Ito-adjusted drift (252 trading days)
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

        # Terminal distribution metrics
        final_prices = price_paths[-1]
        expected_price = float(np.mean(final_prices))
        expected_roi_pct = ((expected_price / initial_price) - 1.0) * 100.0
        profit_probability_pct = float(np.mean(final_prices > initial_price) * 100.0)

        # 95% Value at Risk (5th percentile terminal return)
        fifth_percentile_price = float(np.percentile(final_prices, 5))
        var_95_pct = ((fifth_percentile_price / initial_price) - 1.0) * 100.0

        # Annualized Sharpe Ratio across simulated daily simple returns
        daily_returns = np.diff(price_paths, axis=0) / price_paths[:-1]
        mean_daily = float(np.mean(daily_returns))
        std_daily = float(np.std(daily_returns))
        if std_daily > 0:
            sharpe_ratio = ((mean_daily * cls.TRADING_DAYS_PER_YEAR) - cls.RISK_FREE_RATE) / (
                std_daily * np.sqrt(cls.TRADING_DAYS_PER_YEAR)
            )
        else:
            sharpe_ratio = 0.0

        # Average Maximum Drawdown across all simulated paths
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


st.set_page_config(page_title="Quant AI Risk Engine", page_icon="📈", layout="wide")
st.title("📈 Live Quantitative Risk & Monte Carlo Engine")
st.markdown(
    "Calibrates Geometric Brownian Motion (GBM) directly from **live historical market data** "
    "to compute forward **Sharpe Ratio**, **95% Value at Risk (VaR)**, and **Maximum Drawdown**."
)

with st.sidebar:
    st.header("⚙️ Engine Mode & Parameters")
    mode = st.radio("Data Source", ["Live Market Ticker", "Custom Stress Test"])

    snapshot: Optional[MarketSnapshot] = None
    if mode == "Live Market Ticker":
        preset = st.selectbox(
            "Popular Tickers",
            ["NVDA", "AAPL", "MSFT", "RELIANCE.NS", "TCS.NS", "BTC-USD", "Custom..."],
        )
        ticker_input = st.text_input("Enter Yahoo Finance Ticker", value="GOOGL") if preset == "Custom..." else preset
        lookback = st.selectbox("Calibration Lookback", ["6mo", "1y", "2y"], index=1)
    else:
        initial_price = st.number_input("Initial Asset Price ($)", min_value=1.0, value=100.0, step=10.0)
        custom_return = st.slider("Expected Annual Return (μ)", min_value=-0.50, max_value=0.80, value=0.15, step=0.05)
        custom_vol = st.slider("Annualized Volatility (σ)", min_value=0.05, max_value=1.00, value=0.25, step=0.05)

    horizon_days = st.slider("Forecast Horizon (Trading Days)", min_value=30, max_value=252, value=90, step=15)
    num_simulations = st.select_slider("Monte Carlo Paths", options=[250, 500, 1000, 2000], value=1000)
    lock_seed = st.checkbox("Lock Seed (Reproducible Run)", value=True)
    run_sim = st.button("Run Risk Simulation", type="primary", use_container_width=True)

if mode == "Live Market Ticker":
    with st.spinner(f"Fetching historical data for {ticker_input}..."):
        snapshot = fetch_market_data(ticker_input, period=lookback)

    if snapshot is None:
        st.error(
            f"Could not retrieve sufficient market data for `{ticker_input}`. "
            "Check the ticker symbol (append `.NS` for NSE India stocks like `INFY.NS`)."
        )
        st.stop()

    currency = snapshot.currency_symbol
    start_price = snapshot.current_price
    mu = snapshot.annualized_return
    sigma = snapshot.annualized_volatility
    asset_label = f"{snapshot.ticker} ({lookback} Calibration)"
else:
    currency = "$"
    start_price = float(initial_price)
    mu = float(custom_return)
    sigma = float(custom_vol)
    asset_label = "Custom Stress Scenario"

seed_val = 42 if lock_seed else None
paths, metrics = QuantRiskEngine.run_monte_carlo(
    initial_price=start_price,
    annual_return=mu,
    annual_volatility=sigma,
    horizon_days=horizon_days,
    num_simulations=num_simulations,
    seed=seed_val,
)

# Risk verdict banner
if metrics.sharpe_ratio >= 1.0 and metrics.profit_probability_pct >= 55.0:
    st.success(
        f"✅ {asset_label} | FAVORABLE RISK-ADJUSTED PROFILE | "
        f"Win Prob: {metrics.profit_probability_pct:.1f}% | "
        f"Engine Latency: {metrics.latency_ms:.2f} ms ({num_simulations:,} paths)"
    )
elif metrics.sharpe_ratio >= 0.0:
    st.warning(
        f"⚠️ {asset_label} | MODERATE / NEUTRAL EDGE | "
        f"Win Prob: {metrics.profit_probability_pct:.1f}% | "
        f"Engine Latency: {metrics.latency_ms:.2f} ms ({num_simulations:,} paths)"
    )
else:
    st.error(
        f"❌ {asset_label} | NEGATIVE RISK-ADJUSTED RETURN | "
        f"Win Prob: {metrics.profit_probability_pct:.1f}% | "
        f"Engine Latency: {metrics.latency_ms:.2f} ms ({num_simulations:,} paths)"
    )

# Calibrated empirical stats row (only shown in live mode)
if snapshot is not None:
    st.subheader(f"📡 Live Market Calibration — {snapshot.ticker}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spot Price", f"{currency}{snapshot.current_price:,.2f}")
    c2.metric("Calibrated Annual Drift (μ)", f"{snapshot.annualized_return * 100:+.2f}%")
    c3.metric("Calibrated Volatility (σ)", f"{snapshot.annualized_volatility * 100:.2f}%")
    c4.metric("Market Feed Latency", f"{snapshot.fetch_latency_ms:.1f} ms")

st.subheader(f"📌 {horizon_days}-Day Forward Risk & Performance Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Expected Price", f"{currency}{metrics.expected_price:,.2f}", f"{metrics.expected_roi_pct:+.2f}%")
col2.metric("Annualized Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}")
col3.metric("95% Value at Risk (VaR)", f"{metrics.var_95_pct:+.2f}%")
col4.metric("Avg Max Drawdown", f"{metrics.avg_max_drawdown_pct:.2f}%")

chart_col1, chart_col2 = st.columns(2) if snapshot is not None else (None, None)

confidence_df = pd.DataFrame(
    {
        "95th Percentile (Bull Case)": np.percentile(paths, 95, axis=1),
        "50th Percentile (Median)": np.percentile(paths, 50, axis=1),
        "5th Percentile (VaR Floor)": np.percentile(paths, 5, axis=1),
    }
)

if snapshot is not None and chart_col1 is not None and chart_col2 is not None:
    with chart_col1:
        st.subheader(f"🕰️ Historical Price Trend ({snapshot.ticker})")
        st.line_chart(snapshot.history_df)
    with chart_col2:
        st.subheader(f"📊 Forward Monte Carlo Bands ({num_simulations:,} Paths)")
        st.line_chart(confidence_df)
else:
    st.subheader(f"📊 Forward Monte Carlo Bands ({num_simulations:,} Paths)")
    st.line_chart(confidence_df)