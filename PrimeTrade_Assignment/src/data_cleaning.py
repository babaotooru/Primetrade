"""Data loading, cleaning, validation, and merge logic."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .utils import winsorize_series


SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


def _to_snake_case(name: str) -> str:
    return (
        name.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("__", "_")
    )


def load_raw_data(trades_path: str, sentiment_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw csv files."""
    trades = pd.read_csv(trades_path)
    sentiment = pd.read_csv(sentiment_path)
    return trades, sentiment


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to snake_case."""
    cleaned = df.copy()
    cleaned.columns = [_to_snake_case(col) for col in cleaned.columns]
    return cleaned


def clean_sentiment_data(sentiment: pd.DataFrame) -> pd.DataFrame:
    """Clean fear/greed index data and enforce date semantics."""
    df = standardize_columns(sentiment)

    if "date" not in df.columns:
        raise KeyError("Expected a 'date' column in sentiment data.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.date
    if "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

    if "classification" in df.columns:
        df["classification"] = df["classification"].astype(str).str.strip().str.title()
        df["classification"] = pd.Categorical(
            df["classification"],
            categories=SENTIMENT_ORDER,
            ordered=True,
        )

    df = df.drop_duplicates()
    df = df.dropna(subset=["date", "classification"])
    return df


def _parse_trade_timestamp(df: pd.DataFrame) -> pd.Series:
    """Parse reliable trade timestamp using unix ms first, fallback to IST text timestamp."""
    ts_unix = pd.to_datetime(df.get("timestamp"), unit="ms", errors="coerce", utc=True)

    # Input format is dd-mm-yyyy HH:MM and in IST; parsing without timezone keeps local string semantics.
    ts_ist_text = pd.to_datetime(
        df.get("timestamp_ist"),
        format="%d-%m-%Y %H:%M",
        errors="coerce",
    )

    # Convert parsed IST text to UTC where possible.
    ts_ist_utc = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    valid_idx = ts_ist_text.notna()
    if valid_idx.any():
        ts_ist_utc.loc[valid_idx] = (
            ts_ist_text.loc[valid_idx]
            .dt.tz_localize("Asia/Kolkata", ambiguous="NaT", nonexistent="NaT")
            .dt.tz_convert("UTC")
        )

    return ts_unix.fillna(ts_ist_utc)


def clean_trades_data(trades: pd.DataFrame) -> pd.DataFrame:
    """Clean Hyperliquid trade history and engineer core analysis fields."""
    df = standardize_columns(trades)
    df = df.drop_duplicates().copy()

    numeric_cols = [
        "execution_price",
        "size_tokens",
        "size_usd",
        "start_position",
        "closed_pnl",
        "fee",
        "order_id",
        "trade_id",
        "timestamp",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["side", "direction", "coin", "account"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    df["trade_time_utc"] = _parse_trade_timestamp(df)
    df["date"] = df["trade_time_utc"].dt.date
    df["hour_utc"] = df["trade_time_utc"].dt.hour
    df["day_of_week"] = df["trade_time_utc"].dt.day_name()
    df["month"] = df["trade_time_utc"].dt.to_period("M").astype(str)

    # Keep original PnL, and a winsorized version for robust statistics.
    if "closed_pnl" in df.columns:
        df["closed_pnl_winsorized"] = winsorize_series(df["closed_pnl"], 0.01, 0.99)
        q1 = df["closed_pnl"].quantile(0.25)
        q3 = df["closed_pnl"].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df["pnl_outlier_iqr"] = (df["closed_pnl"] < lower) | (df["closed_pnl"] > upper)
        df["is_win"] = df["closed_pnl"] > 0
        df["is_loss"] = df["closed_pnl"] < 0

    if "size_usd" in df.columns:
        df["size_usd_winsorized"] = winsorize_series(df["size_usd"], 0.01, 0.99)

    if "start_position" in df.columns:
        denom = df["size_usd"].replace(0, np.nan)
        df["position_to_trade_ratio"] = df["start_position"] / denom

    # Basic leverage proxy if explicit leverage is absent.
    if "leverage" not in df.columns:
        df["leverage_proxy"] = (
            (df["size_usd"].abs() / (df["start_position"].abs() + 1e-9))
            .replace([np.inf, -np.inf], np.nan)
            .clip(upper=100)
        )

    df = df.dropna(subset=["date", "trade_time_utc"])
    return df


def merge_trades_with_sentiment(trades_clean: pd.DataFrame, sentiment_clean: pd.DataFrame) -> pd.DataFrame:
    """Attach fear/greed sentiment label to each trade by calendar date."""
    sentiment_subset = sentiment_clean[["date", "classification", "value"]].drop_duplicates(subset=["date"])

    merged = trades_clean.merge(
        sentiment_subset,
        on="date",
        how="left",
        validate="m:1",
    )

    merged = merged.rename(columns={"classification": "sentiment_classification", "value": "sentiment_value"})
    return merged


def build_data_quality_report(raw_trades: pd.DataFrame, cleaned_trades: pd.DataFrame) -> pd.DataFrame:
    """Summarize key quality checks before and after cleaning."""
    report_rows = [
        {
            "check": "row_count",
            "raw": len(raw_trades),
            "cleaned": len(cleaned_trades),
        },
        {
            "check": "duplicate_rows",
            "raw": int(raw_trades.duplicated().sum()),
            "cleaned": int(cleaned_trades.duplicated().sum()),
        },
    ]

    for col in ["closed_pnl", "size_usd", "trade_time_utc", "date"]:
        raw_col = col if col in raw_trades.columns else None
        cleaned_col = col if col in cleaned_trades.columns else None
        report_rows.append(
            {
                "check": f"missing_{col}",
                "raw": int(raw_trades[raw_col].isna().sum()) if raw_col else None,
                "cleaned": int(cleaned_trades[cleaned_col].isna().sum()) if cleaned_col else None,
            }
        )

    if "pnl_outlier_iqr" in cleaned_trades.columns:
        report_rows.append(
            {
                "check": "pnl_outliers_iqr_count",
                "raw": None,
                "cleaned": int(cleaned_trades["pnl_outlier_iqr"].sum()),
            }
        )

    return pd.DataFrame(report_rows)
