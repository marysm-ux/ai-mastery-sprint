from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from risk_engine import MarketSnapshot, QuantRiskEngine, fetch_market_snapshot


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_market_snapshot(ticker: str, period: str = "1y") -> Optional[MarketSnapshot]:
    return fetch_market_snapshot(ticker=ticker, period=period)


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
    st.button("Run Risk Simulation", type="primary", use_container_width=True)

if mode == "Live Market Ticker":
    with st.spinner(f"Fetching historical data for {ticker_input}..."):
        snapshot = get_cached_market_snapshot(ticker_input, period=lookback)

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

confidence_df = pd.DataFrame(
    {
        "95th Percentile (Bull Case)": np.percentile(paths, 95, axis=1),
        "50th Percentile (Median)": np.percentile(paths, 50, axis=1),
        "5th Percentile (VaR Floor)": np.percentile(paths, 5, axis=1),
    }
)

if snapshot is not None:
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader(f"🕰️ Historical Price Trend ({snapshot.ticker})")
        st.line_chart(snapshot.history_df)
    with chart_col2:
        st.subheader(f"📊 Forward Monte Carlo Bands ({num_simulations:,} Paths)")
        st.line_chart(confidence_df)
else:
    st.subheader(f"📊 Forward Monte Carlo Bands ({num_simulations:,} Paths)")
    st.line_chart(confidence_df)