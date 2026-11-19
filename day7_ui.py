import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st


@dataclass
class SimulationMetrics:
    expected_price: float
    expected_roi_pct: float
    var_95_pct: float
    sharpe_ratio: float
    avg_max_drawdown_pct: float
    profit_probability_pct: float
    latency_ms: float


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
        seed: int | None = None,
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

        # 95% Value at Risk (5th percentile outcome relative to initial capital)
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

        # Average Maximum Drawdown (peak-to-trough decline per path)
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
st.title("📈 Quantitative AI Trading & Monte Carlo Risk Engine")
st.markdown(
    "Vectorized Geometric Brownian Motion (GBM) simulator computing institutional risk metrics "
    "(**Sharpe Ratio**, **95% VaR**, and **Maximum Drawdown**) in real time."
)

with st.sidebar:
    st.header("⚙️ Market & Risk Parameters")
    volatility = st.slider("Annualized Volatility (σ)", min_value=0.05, max_value=1.00, value=0.25, step=0.05)
    volume_signal = st.slider("Institutional Volume Signal (0-100)", min_value=0, max_value=100, value=65, step=5)
    horizon_days = st.slider("Simulation Horizon (Trading Days)", min_value=30, max_value=252, value=90, step=15)
    num_simulations = st.select_slider("Monte Carlo Paths", options=[250, 500, 1000, 2000], value=1000)
    lock_seed = st.checkbox("Lock Seed (Reproducible Run)", value=True)
    run_sim = st.button("Run Risk Simulation", type="primary", use_container_width=True)

# Derive annualized drift (expected return) from volume momentum vs volatility drag
implied_annual_return = ((volume_signal - 40) * 0.008) - (volatility * 0.15)

if run_sim or "initialized" not in st.session_state:
    st.session_state["initialized"] = True
    seed_val = 42 if lock_seed else None

    paths, metrics = QuantRiskEngine.run_monte_carlo(
        initial_price=100.0,
        annual_return=implied_annual_return,
        annual_volatility=volatility,
        horizon_days=horizon_days,
        num_simulations=num_simulations,
        seed=seed_val,
    )

    if metrics.sharpe_ratio >= 1.0 and metrics.profit_probability_pct >= 55.0:
        st.success(
            f"✅ TRADE SIGNAL: FAVORABLE RISK-ADJUSTED ALPHA | "
            f"Win Probability: {metrics.profit_probability_pct:.1f}% | "
            f"Vectorized Latency: {metrics.latency_ms:.2f} ms ({num_simulations:,} paths)"
        )
    elif metrics.sharpe_ratio >= 0.0:
        st.warning(
            f"⚠️ TRADE SIGNAL: MODERATE / NEUTRAL EDGE | "
            f"Win Probability: {metrics.profit_probability_pct:.1f}% | "
            f"Vectorized Latency: {metrics.latency_ms:.2f} ms ({num_simulations:,} paths)"
        )
    else:
        st.error(
            f"❌ TRADE SIGNAL: NEGATIVE RISK-ADJUSTED RETURN | "
            f"Win Probability: {metrics.profit_probability_pct:.1f}% | "
            f"Vectorized Latency: {metrics.latency_ms:.2f} ms ({num_simulations:,} paths)"
        )

    st.subheader("📌 Institutional Risk & Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Expected Price", f"${metrics.expected_price:.2f}", f"{metrics.expected_roi_pct:+.2f}%")
    col2.metric("Annualized Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}")
    col3.metric("95% Value at Risk (VaR)", f"{metrics.var_95_pct:+.2f}%")
    col4.metric("Avg Max Drawdown", f"{metrics.avg_max_drawdown_pct:.2f}%")

    st.subheader(f"📊 Confidence Bands ({num_simulations:,} Simulated GBM Paths)")
    confidence_df = pd.DataFrame(
        {
            "95th Percentile (Bull Case)": np.percentile(paths, 95, axis=1),
            "50th Percentile (Median)": np.percentile(paths, 50, axis=1),
            "5th Percentile (VaR Floor)": np.percentile(paths, 5, axis=1),
        }
    )
    st.line_chart(confidence_df)