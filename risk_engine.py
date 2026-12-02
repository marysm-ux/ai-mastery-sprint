import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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


@dataclass
class PortfolioSnapshot:
    tickers: List[str]
    currency_symbol: str
    spot_prices: Dict[str, float]
    annualized_returns: List[float]
    annualized_volatilities: List[float]
    correlation_matrix: np.ndarray
    aligned_history_df: pd.DataFrame
    fetch_latency_ms: float


@dataclass
class PortfolioMetrics:
    expected_value: float
    expected_roi_pct: float
    var_95_pct: float
    cvar_95_pct: float
    sharpe_ratio: float
    avg_max_drawdown_pct: float
    profit_probability_pct: float
    portfolio_annual_vol_pct: float
    diversification_benefit_pct: float
    latency_ms: float


@dataclass
class PortfolioOptimizationResult:
    max_sharpe_weights: List[float]
    max_sharpe_return_pct: float
    max_sharpe_vol_pct: float
    max_sharpe_ratio: float
    min_vol_weights: List[float]
    min_vol_return_pct: float
    min_vol_vol_pct: float
    min_vol_sharpe_ratio: float
    equal_weight_return_pct: float
    equal_weight_vol_pct: float
    equal_weight_sharpe_ratio: float
    sharpe_lift: float
    frontier_vols_pct: List[float]
    frontier_returns_pct: List[float]
    frontier_sharpes: List[float]
    latency_ms: float


def _project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """
    Euclidean projection onto the probability simplex {w >= 0, sum(w) == 1}
    in O(n log n) time (Duchi et al., 2008).
    """
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = (u - (cssv / ind)) > 0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    projected = np.maximum(v - theta, 0.0)
    total = float(np.sum(projected))
    return projected / total if total > 0 else np.full_like(v, 1.0 / len(v))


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


def fetch_portfolio_snapshot(tickers: List[str], period: str = "1y") -> Optional[PortfolioSnapshot]:
    """Fetches aligned historical closes for 2+ tickers and calibrates their empirical correlation matrix."""
    start_time = time.perf_counter()
    cleaned: List[str] = []
    for raw in tickers:
        sym = raw.strip().upper()
        if sym and sym not in cleaned:
            cleaned.append(sym)

    if len(cleaned) < 2:
        return None

    series_map: Dict[str, pd.Series] = {}
    for sym in cleaned:
        hist = yf.Ticker(sym).history(period=period)
        if hist.empty or "Close" not in hist.columns:
            return None
        close = hist["Close"].dropna().copy()
        if getattr(close.index, "tz", None) is not None:
            close.index = close.index.tz_localize(None)
        close.index = close.index.normalize()
        series_map[sym] = close

    aligned_df = pd.concat(series_map, axis=1).dropna()
    if len(aligned_df) < 30:
        return None

    price_matrix = aligned_df.to_numpy(dtype=float)
    log_returns = np.diff(np.log(price_matrix), axis=0)

    mean_daily = np.mean(log_returns, axis=0)
    std_daily = np.std(log_returns, axis=0, ddof=1)

    annual_vols = std_daily * np.sqrt(252)
    annual_returns = (mean_daily * 252) + (0.5 * (annual_vols ** 2))
    corr_matrix = np.corrcoef(log_returns, rowvar=False)

    all_inr = all(sym.endswith((".NS", ".BO")) for sym in cleaned)
    currency = "₹" if all_inr else "$"
    spot_prices = {sym: float(aligned_df[sym].iloc[-1]) for sym in cleaned}
    fetch_latency_ms = (time.perf_counter() - start_time) * 1000.0

    return PortfolioSnapshot(
        tickers=cleaned,
        currency_symbol=currency,
        spot_prices=spot_prices,
        annualized_returns=[float(x) for x in annual_returns],
        annualized_volatilities=[float(x) for x in annual_vols],
        correlation_matrix=corr_matrix,
        aligned_history_df=aligned_df,
        fetch_latency_ms=fetch_latency_ms,
    )


class QuantRiskEngine:
    """Vectorized Geometric Brownian Motion (GBM) Monte Carlo & Markowitz Optimization engine."""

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

    @classmethod
    def run_portfolio_monte_carlo(
        cls,
        initial_capital: float,
        weights: List[float],
        annual_returns: List[float],
        annual_volatilities: List[float],
        correlation_matrix: np.ndarray,
        horizon_days: int,
        num_simulations: int,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, PortfolioMetrics]:
        """
        Simulates a correlated multi-asset buy-and-hold portfolio using Cholesky
        decomposition (L @ L.T = R) in pure vectorized NumPy.
        """
        start_time = time.perf_counter()

        w = np.asarray(weights, dtype=float)
        mu = np.asarray(annual_returns, dtype=float)
        sigma = np.asarray(annual_volatilities, dtype=float)
        corr = np.asarray(correlation_matrix, dtype=float)
        n_assets = len(w)

        if n_assets < 2:
            raise ValueError("Portfolio simulation requires at least 2 assets.")
        if not (len(mu) == len(sigma) == n_assets) or corr.shape != (n_assets, n_assets):
            raise ValueError("Input dimensions for weights, returns, volatilities, and correlation matrix must match.")
        if np.any(w < 0) or not np.isclose(np.sum(w), 1.0, atol=1e-4):
            raise ValueError("Portfolio weights must be non-negative and sum to 1.0.")

        try:
            chol = np.linalg.cholesky(corr)
        except np.linalg.LinAlgError:
            chol = np.linalg.cholesky(corr + np.eye(n_assets) * 1e-6)

        rng = np.random.default_rng(seed)
        dt = 1.0 / cls.TRADING_DAYS_PER_YEAR

        uncorrelated_z = rng.standard_normal((horizon_days, num_simulations, n_assets))
        correlated_z = uncorrelated_z @ chol.T

        drift = (mu - 0.5 * (sigma ** 2)) * dt
        shocks = (sigma * np.sqrt(dt)) * correlated_z
        asset_growth = np.exp(np.cumsum(drift + shocks, axis=0))

        weighted_growth = np.tensordot(asset_growth, w, axes=([-1], [0]))
        start_row = np.full((1, num_simulations), initial_capital)
        portfolio_paths = np.vstack([start_row, initial_capital * weighted_growth])

        final_values = portfolio_paths[-1]
        expected_value = float(np.mean(final_values))
        expected_roi_pct = ((expected_value / initial_capital) - 1.0) * 100.0
        profit_probability_pct = float(np.mean(final_values > initial_capital) * 100.0)

        fifth_percentile = float(np.percentile(final_values, 5))
        var_95_pct = ((fifth_percentile / initial_capital) - 1.0) * 100.0
        tail_losses = final_values[final_values <= fifth_percentile]
        cvar_95_pct = ((float(np.mean(tail_losses)) / initial_capital) - 1.0) * 100.0

        daily_returns = np.diff(portfolio_paths, axis=0) / portfolio_paths[:-1]
        mean_daily = float(np.mean(daily_returns))
        std_daily = float(np.std(daily_returns))
        if std_daily > 0:
            sharpe_ratio = ((mean_daily * cls.TRADING_DAYS_PER_YEAR) - cls.RISK_FREE_RATE) / (
                std_daily * np.sqrt(cls.TRADING_DAYS_PER_YEAR)
            )
        else:
            sharpe_ratio = 0.0

        running_peaks = np.maximum.accumulate(portfolio_paths, axis=0)
        drawdowns = (portfolio_paths - running_peaks) / running_peaks
        avg_max_drawdown_pct = float(np.mean(np.min(drawdowns, axis=0)) * 100.0)

        cov_matrix = np.outer(sigma, sigma) * corr
        portfolio_vol = float(np.sqrt(max(w @ cov_matrix @ w, 0.0)))
        undiversified_vol = float(np.dot(w, sigma))
        diversification_benefit_pct = max(undiversified_vol - portfolio_vol, 0.0) * 100.0

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        metrics = PortfolioMetrics(
            expected_value=expected_value,
            expected_roi_pct=expected_roi_pct,
            var_95_pct=var_95_pct,
            cvar_95_pct=cvar_95_pct,
            sharpe_ratio=sharpe_ratio,
            avg_max_drawdown_pct=avg_max_drawdown_pct,
            profit_probability_pct=profit_probability_pct,
            portfolio_annual_vol_pct=portfolio_vol * 100.0,
            diversification_benefit_pct=diversification_benefit_pct,
            latency_ms=latency_ms,
        )
        return portfolio_paths, metrics

    @classmethod
    def optimize_portfolio_weights(
        cls,
        annual_returns: List[float],
        annual_volatilities: List[float],
        correlation_matrix: np.ndarray,
        num_samples: int = 4000,
        seed: Optional[int] = 42,
    ) -> PortfolioOptimizationResult:
        """
        Computes long-only Markowitz Mean-Variance optimal portfolios (Max Sharpe &
        Min Volatility) and the Efficient Frontier in pure vectorized NumPy using
        Dirichlet sampling followed by Simplex-Projected Gradient refinement.
        """
        start_time = time.perf_counter()

        mu = np.asarray(annual_returns, dtype=float)
        sigma = np.asarray(annual_volatilities, dtype=float)
        corr = np.asarray(correlation_matrix, dtype=float)
        n_assets = len(mu)

        if n_assets < 2:
            raise ValueError("Portfolio optimization requires at least 2 assets.")
        if len(sigma) != n_assets or corr.shape != (n_assets, n_assets):
            raise ValueError("Input dimensions for returns, volatilities, and correlation matrix must match.")

        cov = np.outer(sigma, sigma) * corr
        # Guarantee symmetric positive-definite covariance for smooth numerical gradients
        cov = 0.5 * (cov + cov.T) + np.eye(n_assets) * 1e-8
        excess_mu = mu - cls.RISK_FREE_RATE

        rng = np.random.default_rng(seed)
        eq_w = np.full((1, n_assets), 1.0 / n_assets)
        corners = np.eye(n_assets)

        half = max(num_samples // 2, 100)
        uniform_dir = rng.dirichlet(np.ones(n_assets), size=half)
        concentrated_dir = rng.dirichlet(np.full(n_assets, 0.35), size=half)
        candidates = np.vstack([eq_w, corners, uniform_dir, concentrated_dir])

        cand_returns = candidates @ mu
        cand_vars = np.maximum(np.einsum("ij,jk,ik->i", candidates, cov, candidates), 1e-12)
        cand_vols = np.sqrt(cand_vars)
        cand_sharpes = (cand_returns - cls.RISK_FREE_RATE) / cand_vols

        def _eval_portfolio(w: np.ndarray) -> Tuple[float, float, float]:
            ret = float(w @ mu)
            var = max(float(w @ cov @ w), 1e-12)
            vol = float(np.sqrt(var))
            sharpe = (ret - cls.RISK_FREE_RATE) / vol
            return ret, vol, sharpe

        # 1. Refine Max Sharpe Ratio portfolio via Simplex-Projected Gradient Ascent
        w_sharpe = candidates[int(np.argmax(cand_sharpes))].copy()
        _, best_s_vol, best_sharpe = _eval_portfolio(w_sharpe)

        for _ in range(80):
            cov_w = cov @ w_sharpe
            grad = (excess_mu / best_s_vol) - (best_sharpe / (best_s_vol ** 2)) * cov_w
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm < 1e-10:
                break
            direction = grad / grad_norm
            improved = False
            for step in (0.25, 0.08, 0.02, 0.005, 0.001):
                trial = _project_onto_simplex(w_sharpe + step * direction)
                _, t_vol, t_sharpe = _eval_portfolio(trial)
                if t_sharpe > best_sharpe + 1e-9:
                    w_sharpe, best_s_vol, best_sharpe = trial, t_vol, t_sharpe
                    improved = True
                    break
            if not improved:
                break

        # 2. Refine Minimum Volatility portfolio via Simplex-Projected Gradient Descent
        w_min_vol = candidates[int(np.argmin(cand_vars))].copy()
        best_var = max(float(w_min_vol @ cov @ w_min_vol), 1e-12)

        for _ in range(80):
            grad = 2.0 * (cov @ w_min_vol)
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm < 1e-10:
                break
            direction = grad / grad_norm
            improved = False
            for step in (0.25, 0.08, 0.02, 0.005, 0.001):
                trial = _project_onto_simplex(w_min_vol - step * direction)
                t_var = max(float(trial @ cov @ trial), 1e-12)
                if t_var < best_var - 1e-10:
                    w_min_vol, best_var = trial, t_var
                    improved = True
                    break
            if not improved:
                break

        ms_ret, ms_vol, ms_sharpe = _eval_portfolio(w_sharpe)
        mv_ret, mv_vol, mv_sharpe = _eval_portfolio(w_min_vol)
        eq_ret, eq_vol, eq_sharpe = _eval_portfolio(eq_w[0])

        # Downsample feasible cloud to 250 representative frontier points for compact API payloads & UI plots
        cloud_size = min(250, len(candidates))
        stride = max(1, len(candidates) // cloud_size)
        sample_idx = np.arange(0, len(candidates), stride)[:cloud_size]

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return PortfolioOptimizationResult(
            max_sharpe_weights=[float(x) for x in w_sharpe],
            max_sharpe_return_pct=ms_ret * 100.0,
            max_sharpe_vol_pct=ms_vol * 100.0,
            max_sharpe_ratio=ms_sharpe,
            min_vol_weights=[float(x) for x in w_min_vol],
            min_vol_return_pct=mv_ret * 100.0,
            min_vol_vol_pct=mv_vol * 100.0,
            min_vol_sharpe_ratio=mv_sharpe,
            equal_weight_return_pct=eq_ret * 100.0,
            equal_weight_vol_pct=eq_vol * 100.0,
            equal_weight_sharpe_ratio=eq_sharpe,
            sharpe_lift=ms_sharpe - eq_sharpe,
            frontier_vols_pct=[float(x) * 100.0 for x in cand_vols[sample_idx]],
            frontier_returns_pct=[float(x) * 100.0 for x in cand_returns[sample_idx]],
            frontier_sharpes=[float(x) for x in cand_sharpes[sample_idx]],
            latency_ms=latency_ms,
        )