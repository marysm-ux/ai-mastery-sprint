from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from risk_engine import (
    MarketSnapshot,
    PortfolioSnapshot,
    QuantRiskEngine,
    fetch_market_snapshot,
    fetch_portfolio_snapshot,
)


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_market_snapshot(ticker: str, period: str = "1y") -> Optional[MarketSnapshot]:
    return fetch_market_snapshot(ticker=ticker, period=period)


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_portfolio_snapshot(tickers: Tuple[str, ...], period: str = "1y") -> Optional[PortfolioSnapshot]:
    return fetch_portfolio_snapshot(tickers=list(tickers), period=period)


st.set_page_config(page_title="Quant AI Risk Engine", page_icon="📈", layout="wide")
st.title("📈 Live Quantitative Risk & Monte Carlo Engine")
st.markdown(
    "Vectorized Geometric Brownian Motion (GBM), **Cholesky Correlated Portfolio**, and "
    "**Markowitz Mean-Variance Optimizer** computing **Sharpe Ratio**, **95% VaR**, **95% CVaR**, and **Efficient Frontier**."
)

with st.sidebar:
    st.header("⚙️ Engine Mode & Parameters")
    mode = st.radio(
        "Simulation Mode",
        ["Live Market Ticker", "Multi-Asset Portfolio (Cholesky)", "Custom Stress Test"],
    )

    if mode == "Live Market Ticker":
        preset = st.selectbox(
            "Popular Tickers",
            ["NVDA", "AAPL", "MSFT", "RELIANCE.NS", "TCS.NS", "BTC-USD", "Custom..."],
        )
        ticker_input = st.text_input("Enter Yahoo Finance Ticker", value="GOOGL") if preset == "Custom..." else preset
        lookback = st.selectbox("Calibration Lookback", ["6mo", "1y", "2y"], index=1)
    elif mode == "Multi-Asset Portfolio (Cholesky)":
        basket = st.selectbox(
            "Portfolio Basket",
            ["US Tech Trio", "India NSE Leaders", "Custom Basket"],
        )
        if basket == "US Tech Trio":
            selected_tickers: List[str] = ["NVDA", "AAPL", "MSFT"]
        elif basket == "India NSE Leaders":
            selected_tickers = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
        else:
            raw_tickers = st.text_input("Comma-separated Tickers (2-6)", value="NVDA, AAPL, GLD")
            selected_tickers = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
        allocation_strategy = st.selectbox(
            "Weight Allocation Strategy",
            ["Max Sharpe (Markowitz Optimal)", "Min Volatility (Defensive)", "Equal Weight (1/N)"],
        )
        initial_capital = st.number_input("Initial Portfolio Capital", min_value=100.0, value=10000.0, step=1000.0)
        lookback = st.selectbox("Calibration Lookback", ["6mo", "1y", "2y"], index=1)
    else:
        initial_price = st.number_input("Initial Asset Price ($)", min_value=1.0, value=100.0, step=10.0)
        custom_return = st.slider("Expected Annual Return (μ)", min_value=-0.50, max_value=0.80, value=0.15, step=0.05)
        custom_vol = st.slider("Annualized Volatility (σ)", min_value=0.05, max_value=1.00, value=0.25, step=0.05)

    horizon_days = st.slider("Forecast Horizon (Trading Days)", min_value=30, max_value=252, value=90, step=15)
    num_simulations = st.select_slider("Monte Carlo Paths", options=[250, 500, 1000, 2000], value=1000)
    lock_seed = st.checkbox("Lock Seed (Reproducible Run)", value=True)
    st.button("Run Risk Simulation", type="primary", use_container_width=True)

seed_val = 42 if lock_seed else None

if mode == "Multi-Asset Portfolio (Cholesky)":
    if len(set(selected_tickers)) < 2:
        st.error("Enter at least 2 unique tickers to run a correlated Cholesky portfolio simulation.")
        st.stop()

    with st.spinner(f"Calibrating empirical covariance matrix & Markowitz frontier for {', '.join(selected_tickers)}..."):
        port_snap = get_cached_portfolio_snapshot(tuple(selected_tickers), period=lookback)

    if port_snap is None:
        st.error(f"Could not fetch aligned historical prices for `{', '.join(selected_tickers)}`.")
        st.stop()

    opt = QuantRiskEngine.optimize_portfolio_weights(
        annual_returns=port_snap.annualized_returns,
        annual_volatilities=port_snap.annualized_volatilities,
        correlation_matrix=port_snap.correlation_matrix,
        num_samples=4000,
        seed=seed_val,
    )

    if allocation_strategy == "Max Sharpe (Markowitz Optimal)":
        weights = opt.max_sharpe_weights
    elif allocation_strategy == "Min Volatility (Defensive)":
        weights = opt.min_vol_weights
    else:
        weights = [1.0 / len(port_snap.tickers)] * len(port_snap.tickers)

    paths, metrics = QuantRiskEngine.run_portfolio_monte_carlo(
        initial_capital=float(initial_capital),
        weights=weights,
        annual_returns=port_snap.annualized_returns,
        annual_volatilities=port_snap.annualized_volatilities,
        correlation_matrix=port_snap.correlation_matrix,
        horizon_days=horizon_days,
        num_simulations=num_simulations,
        seed=seed_val,
    )
    currency = port_snap.currency_symbol

    st.info(
        f"🔗 {allocation_strategy} ({', '.join(port_snap.tickers)}) | "
        f"Markowitz Sharpe Lift vs Equal Weight: {opt.sharpe_lift:+.2f} | "
        f"Win Prob: {metrics.profit_probability_pct:.1f}% | "
        f"Compute: {metrics.latency_ms + opt.latency_ms:.2f} ms"
    )

    st.subheader(f"📌 {horizon_days}-Day Correlated Portfolio Risk Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Expected Value", f"{currency}{metrics.expected_value:,.2f}", f"{metrics.expected_roi_pct:+.2f}%")
    c2.metric("Annualized Sharpe", f"{metrics.sharpe_ratio:.2f}", f"Opt {opt.max_sharpe_ratio:.2f}", delta_color="off")
    c3.metric("95% VaR / CVaR", f"{metrics.var_95_pct:+.2f}%", f"CVaR {metrics.cvar_95_pct:+.2f}%", delta_color="off")
    c4.metric("Avg Max Drawdown", f"{metrics.avg_max_drawdown_pct:.2f}%")
    c5.metric(
        "Diversification Edge",
        f"-{metrics.diversification_benefit_pct:.2f}% vol",
        f"Port σ {metrics.portfolio_annual_vol_pct:.1f}%",
        delta_color="off",
    )

    confidence_df = pd.DataFrame(
        {
            "95th Percentile (Bull Case)": np.percentile(paths, 95, axis=1),
            "50th Percentile (Median)": np.percentile(paths, 50, axis=1),
            "5th Percentile (VaR Floor)": np.percentile(paths, 5, axis=1),
        }
    )

    col_left, col_right = st.columns([1, 1.4])
    with col_left:
        st.subheader("⚖️ Markowitz Optimal Weights")
        weights_df = pd.DataFrame(
            {
                "Max Sharpe": [f"{w * 100:.1f}%" for w in opt.max_sharpe_weights],
                "Min Volatility": [f"{w * 100:.1f}%" for w in opt.min_vol_weights],
                "Active Weight": [f"{w * 100:.1f}%" for w in weights],
            },
            index=port_snap.tickers,
        )
        st.dataframe(weights_df, use_container_width=True)

        st.subheader("🧮 Empirical Correlation Matrix")
        corr_df = pd.DataFrame(
            port_snap.correlation_matrix,
            index=port_snap.tickers,
            columns=port_snap.tickers,
        )
        st.dataframe(corr_df.style.format("{:.3f}"), use_container_width=True)

    with col_right:
        st.subheader(f"📊 Forward Portfolio Confidence Bands ({num_simulations:,} Paths)")
        st.line_chart(confidence_df)

        st.subheader("🎯 Markowitz Efficient Frontier (Risk vs Return)")
        frontier_df = pd.DataFrame(
            {
                "Annual Volatility (%)": opt.frontier_vols_pct
                + [opt.max_sharpe_vol_pct, opt.min_vol_vol_pct, opt.equal_weight_vol_pct],
                "Expected Return (%)": opt.frontier_returns_pct
                + [opt.max_sharpe_return_pct, opt.min_vol_return_pct, opt.equal_weight_return_pct],
                "Portfolio": (["Feasible Cloud"] * len(opt.frontier_vols_pct))
                + ["Max Sharpe", "Min Volatility", "Equal Weight"],
            }
        )
        st.scatter_chart(
            frontier_df,
            x="Annual Volatility (%)",
            y="Expected Return (%)",
            color="Portfolio",
        )

else:
    snapshot: Optional[MarketSnapshot] = None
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