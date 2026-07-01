"""Utility helpers for PrimeTrade sentiment-performance analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProjectPaths:
    """Centralized project paths used across the analysis pipeline."""

    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def src_dir(self) -> Path:
        return self.root / "src"

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def output_dir(self) -> Path:
        return self.root / "outputs"


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create directories if they do not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def winsorize_series(series: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """Clip extreme values to robust quantile boundaries."""
    if series.dropna().empty:
        return series
    lower = series.quantile(lower_q)
    upper = series.quantile(upper_q)
    return series.clip(lower=lower, upper=upper)


def max_drawdown(pnl_series: pd.Series) -> float:
    """Compute max drawdown from cumulative PnL curve."""
    if pnl_series.dropna().empty:
        return float("nan")
    curve = pnl_series.fillna(0).cumsum()
    running_max = curve.cummax()
    drawdown = curve - running_max
    return float(drawdown.min())


def longest_losing_streak(pnl_series: pd.Series) -> int:
    """Count longest consecutive sequence of strictly negative PnL values."""
    streak = 0
    max_streak = 0
    for value in pnl_series.fillna(0):
        if value < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    return max_streak


def sharpe_like(returns: pd.Series, periods: int = 365) -> float:
    """Simple annualized Sharpe-like ratio without risk-free rate."""
    std = returns.std(ddof=0)
    if pd.isna(std) or std == 0:
        return float("nan")
    return float((returns.mean() / std) * np.sqrt(periods))


def sortino_like(returns: pd.Series, periods: int = 365) -> float:
    """Simple annualized Sortino-like ratio using downside deviation."""
    downside = returns[returns < 0]
    downside_std = downside.std(ddof=0)
    if pd.isna(downside_std) or downside_std == 0:
        return float("nan")
    return float((returns.mean() / downside_std) * np.sqrt(periods))
