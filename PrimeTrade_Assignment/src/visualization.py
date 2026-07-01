"""Visualization utilities for PrimeTrade assignment deliverables."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns


sns.set_theme(style="whitegrid", context="talk")


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_sentiment_pnl(sentiment_metrics: pd.DataFrame, out_dir: Path) -> None:
    data = sentiment_metrics.sort_values("avg_pnl", ascending=False)
    plt.figure(figsize=(11, 6))
    sns.barplot(data=data, x="sentiment_classification", y="avg_pnl", palette="viridis")
    plt.title("Average Closed PnL by Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Average Closed PnL")
    _save_fig(out_dir / "pnl_by_sentiment.png")


def plot_leverage_analysis(leverage_df: pd.DataFrame, out_dir: Path) -> None:
    if leverage_df.empty:
        return
    plt.figure(figsize=(11, 6))
    sns.barplot(data=leverage_df, x="leverage_bucket", y="avg_pnl", palette="magma")
    plt.title("Leverage Bucket vs Average PnL")
    plt.xlabel("Leverage Bucket")
    plt.ylabel("Average Closed PnL")
    _save_fig(out_dir / "leverage_analysis.png")


def plot_trader_rankings(trader_ranking: pd.DataFrame, out_dir: Path, top_n: int = 15) -> None:
    if trader_ranking.empty:
        return
    data = trader_ranking.head(top_n).copy()
    plt.figure(figsize=(13, 7))
    sns.barplot(data=data, x="rank_score", y="account", palette="cubehelix")
    plt.title(f"Top {top_n} Trader Rankings")
    plt.xlabel("Rank Score")
    plt.ylabel("Account")
    _save_fig(out_dir / "trader_rankings.png")


def plot_pnl_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(11, 6))
    sns.histplot(df["closed_pnl"].dropna(), bins=120, kde=True, color="#1f77b4")
    plt.title("PnL Distribution")
    plt.xlabel("Closed PnL")
    plt.ylabel("Frequency")
    _save_fig(out_dir / "pnl_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    corr = df.select_dtypes(include=["number"]).corr(numeric_only=True)
    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    _save_fig(out_dir / "heatmap.png")


def plot_symbol_performance(symbol_df: pd.DataFrame, out_dir: Path, top_n: int = 15) -> None:
    if symbol_df.empty:
        return
    data = symbol_df.head(top_n)
    plt.figure(figsize=(13, 7))
    sns.barplot(data=data, x="total_pnl", y="coin", palette="Spectral")
    plt.title(f"Top {top_n} Symbols by Total PnL")
    plt.xlabel("Total Closed PnL")
    plt.ylabel("Symbol")
    _save_fig(out_dir / "symbol_performance.png")


def plot_time_series(trend_df: pd.DataFrame, out_dir: Path) -> None:
    if trend_df.empty:
        return
    plt.figure(figsize=(14, 6))
    plt.plot(trend_df["date"], trend_df["daily_pnl"], label="Daily PnL", alpha=0.4)
    plt.plot(trend_df["date"], trend_df["rolling_7d_pnl"], label="Rolling 7D", linewidth=2)
    plt.plot(trend_df["date"], trend_df["rolling_30d_pnl"], label="Rolling 30D", linewidth=2)
    plt.title("Daily PnL with Rolling Trends")
    plt.xlabel("Date")
    plt.ylabel("PnL")
    plt.legend()
    _save_fig(out_dir / "time_series_pnl.png")


def plot_box_violin(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(11, 6))
    sns.boxplot(data=df, x="sentiment_classification", y="closed_pnl", palette="Set2")
    plt.title("PnL Box Plot by Sentiment")
    _save_fig(out_dir / "pnl_boxplot_by_sentiment.png")

    plt.figure(figsize=(11, 6))
    sns.violinplot(data=df, x="sentiment_classification", y="closed_pnl", palette="Set3", inner="quart")
    plt.title("PnL Violin Plot by Sentiment")
    _save_fig(out_dir / "pnl_violin_by_sentiment.png")


def plot_scatter(df: pd.DataFrame, out_dir: Path) -> None:
    plt.figure(figsize=(11, 6))
    sns.scatterplot(
        data=df.sample(min(20000, len(df)), random_state=42),
        x="size_usd",
        y="closed_pnl",
        hue="sentiment_classification",
        alpha=0.5,
        s=18,
    )
    plt.title("Trade Size vs PnL by Sentiment")
    plt.xlabel("Size USD")
    plt.ylabel("Closed PnL")
    _save_fig(out_dir / "size_vs_pnl_scatter.png")


def plot_pairplot(df: pd.DataFrame, out_dir: Path) -> None:
    cols = ["closed_pnl", "size_usd", "execution_price", "fee", "leverage_proxy"]
    sample = df[cols].dropna().sample(min(3000, len(df.dropna(subset=cols))), random_state=42)
    if sample.empty:
        return
    grid = sns.pairplot(sample, diag_kind="kde")
    grid.fig.suptitle("Pair Plot of Core Numeric Features", y=1.02)
    grid.savefig(out_dir / "pairplot.png", dpi=180)
    plt.close("all")


def plot_pie_and_treemap(behavior_metrics: Dict[str, pd.DataFrame], out_dir: Path) -> None:
    side_ratio = behavior_metrics.get("side_ratio", pd.DataFrame())
    symbol_df = behavior_metrics.get("symbol_performance", pd.DataFrame())

    if not side_ratio.empty:
        plt.figure(figsize=(8, 8))
        plt.pie(side_ratio["ratio"], labels=side_ratio["side"], autopct="%1.1f%%", startangle=90)
        plt.title("Buy vs Sell Ratio")
        _save_fig(out_dir / "buy_sell_ratio_pie.png")

    if not symbol_df.empty:
        top = symbol_df.head(20)
        fig = px.treemap(top, path=["coin"], values="volume_usd", color="total_pnl", color_continuous_scale="RdYlGn")
        fig.update_layout(title="Treemap: Symbol Share by Traded Volume and PnL")
        fig.write_html(str(out_dir / "symbol_treemap.html"))


def generate_all_charts(df: pd.DataFrame, results, out_dir: Path) -> None:
    """Generate all required chart types and save to images directory."""
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_sentiment_pnl(results.sentiment_metrics, out_dir)
    plot_leverage_analysis(results.risk_metrics["leverage_performance"], out_dir)
    plot_trader_rankings(results.trader_ranking, out_dir)
    plot_pnl_distribution(df, out_dir)
    plot_correlation_heatmap(df, out_dir)
    plot_symbol_performance(results.behavior_metrics["symbol_performance"], out_dir)
    plot_time_series(results.advanced_metrics["trend"], out_dir)
    plot_box_violin(df, out_dir)
    plot_scatter(df, out_dir)
    plot_pairplot(df, out_dir)
    plot_pie_and_treemap(results.behavior_metrics, out_dir)
