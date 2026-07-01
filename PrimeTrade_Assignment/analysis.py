"""Entrypoint script to run the full PrimeTrade assignment workflow.

Usage:
    python analysis.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis import run_full_analysis
from src.data_cleaning import (
    build_data_quality_report,
    clean_sentiment_data,
    clean_trades_data,
    load_raw_data,
    merge_trades_with_sentiment,
)
from src.utils import ProjectPaths, ensure_directories
from src.visualization import generate_all_charts


def _write_markdown_report(project_paths: ProjectPaths, results) -> None:
    report_path = project_paths.reports_dir / "Final_Report.md"
    risk_summary = results.risk_metrics["risk_summary"].iloc[0].to_dict()

    lines = [
        "# PrimeTrade.ai Assignment - Final Report",
        "",
        "## 1. Introduction",
        "This report analyzes the relationship between Bitcoin market sentiment (Fear & Greed Index) and Hyperliquid trader performance.",
        "",
        "## 2. Objectives",
        "- Quantify sentiment-performance relationships",
        "- Profile trader behavior and risk",
        "- Propose practical strategy and platform recommendations",
        "",
        "## 3. Methodology",
        "- Data cleaning and quality validation",
        "- Date-based sentiment-trade merge",
        "- EDA, sentiment analysis, trader ranking, behavior and risk analytics",
        "- Statistical testing and trend analysis",
        "",
        "## 4. Data Cleaning",
        "- Standardized column names to snake_case",
        "- Converted timestamps to UTC and extracted date/hour/day/month fields",
        "- Removed duplicate rows",
        "- Coerced numeric fields and handled parse errors as NaN",
        "- Flagged outliers using IQR and winsorized key features for robust estimates",
        "",
        "## 5. EDA and Statistical Findings",
        f"- ANOVA p-value across sentiment groups: {results.advanced_metrics['hypothesis_test']['anova_pvalue']:.6f}",
        f"- Max drawdown (daily PnL): {risk_summary['max_drawdown']:.2f}",
        f"- Longest losing streak: {int(risk_summary['longest_losing_streak'])}",
        f"- Sharpe-like ratio: {risk_summary['sharpe_like']:.3f}",
        f"- Sortino-like ratio: {risk_summary['sortino_like']:.3f}",
        "",
        "## 6. Business Insights (Top 25)",
    ]

    lines.extend([f"{idx + 1}. {insight}" for idx, insight in enumerate(results.business_insights[:25])])

    lines.append("")
    lines.append("## 7. Recommendations")
    lines.extend([f"- {rec}" for rec in results.recommendations])
    lines.append("")
    lines.append("## 8. Conclusion")
    lines.append("Sentiment-aware risk controls and trader-specific governance can improve risk-adjusted profitability in crypto derivatives markets.")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def _write_presentation_outline(project_paths: ProjectPaths, results) -> None:
    ppt_outline = project_paths.reports_dir / "Presentation.md"
    lines = [
        "# PrimeTrade.ai Assignment Presentation (10-12 slides)",
        "",
        "## Slide 1: Title",
        "Sentiment vs Hyperliquid Trader Performance",
        "",
        "## Slide 2: Objective and Dataset",
        "- Fear & Greed Index + 211k+ trade records",
        "",
        "## Slide 3: Data Cleaning Pipeline",
        "- Missing data, duplicates, timestamp conversion, outlier handling",
        "",
        "## Slide 4: EDA Overview",
        "- Distribution, correlations, activity patterns",
        "",
        "## Slide 5: Sentiment Analysis",
        "- Avg/median PnL, win/loss rates by sentiment",
        "",
        "## Slide 6: Trader Rankings",
        "- Multi-factor rank score and consistency",
        "",
        "## Slide 7: Trading Behavior",
        "- Symbol, direction, hourly, daily trends",
        "",
        "## Slide 8: Risk Analysis",
        "- Drawdown, leverage buckets, losing streaks",
        "",
        "## Slide 9: Advanced Analytics",
        "- ANOVA, rolling trends, clustering/PCA",
        "",
        "## Slide 10: Top Insights",
    ]
    lines.extend([f"- {insight}" for insight in results.business_insights[:8]])
    lines.extend(
        [
            "",
            "## Slide 11: Recommendations",
            *[f"- {r}" for r in results.recommendations[:6]],
            "",
            "## Slide 12: Implementation Roadmap",
            "- Deploy sentiment-aware execution and risk controls",
        ]
    )
    ppt_outline.write_text("\n".join(lines), encoding="utf-8")


def _write_outputs(project_paths: ProjectPaths, merged_df: pd.DataFrame, results) -> None:
    ensure_directories([project_paths.output_dir, project_paths.images_dir, project_paths.reports_dir])

    merged_df.to_csv(project_paths.output_dir / "merged_cleaned_data.csv", index=False)
    results.sentiment_metrics.to_csv(project_paths.output_dir / "sentiment_metrics.csv", index=False)
    results.trader_ranking.to_csv(project_paths.output_dir / "trader_ranking.csv", index=False)
    results.behavior_metrics["symbol_performance"].to_csv(project_paths.output_dir / "symbol_performance.csv", index=False)
    results.risk_metrics["leverage_performance"].to_csv(project_paths.output_dir / "leverage_performance.csv", index=False)
    results.advanced_metrics["trend"].to_csv(project_paths.output_dir / "trend_metrics.csv", index=False)

    insights_file = project_paths.output_dir / "business_insights.txt"
    insights_file.write_text("\n".join([f"{i + 1}. {v}" for i, v in enumerate(results.business_insights)]), encoding="utf-8")

    rec_file = project_paths.output_dir / "recommendations.txt"
    rec_file.write_text("\n".join([f"- {r}" for r in results.recommendations]), encoding="utf-8")


def main() -> None:
    project_root = Path(__file__).resolve().parent
    paths = ProjectPaths(project_root)

    trades_raw, sentiment_raw = load_raw_data(
        trades_path=str(paths.data_dir / "historical_trader_data.csv"),
        sentiment_path=str(paths.data_dir / "fear_greed_index.csv"),
    )

    sentiment_clean = clean_sentiment_data(sentiment_raw)
    trades_clean = clean_trades_data(trades_raw)
    merged = merge_trades_with_sentiment(trades_clean, sentiment_clean)

    quality_report = build_data_quality_report(trades_raw, merged)
    ensure_directories([paths.output_dir])
    quality_report.to_csv(paths.output_dir / "data_quality_report.csv", index=False)

    results = run_full_analysis(merged)
    _write_outputs(paths, merged, results)
    generate_all_charts(merged, results, paths.images_dir)

    _write_markdown_report(paths, results)
    _write_presentation_outline(paths, results)

    # Placeholders expected by requested structure.
    (paths.reports_dir / "Final_Report.pdf").write_text(
        "Placeholder: Convert reports/Final_Report.md to PDF after running analysis.",
        encoding="utf-8",
    )
    (paths.reports_dir / "Presentation.pptx").write_text(
        "Placeholder: Convert reports/Presentation.md to PPTX after running analysis.",
        encoding="utf-8",
    )

    print("PrimeTrade assignment pipeline completed.")
    print(f"Outputs: {paths.output_dir}")
    print(f"Charts: {paths.images_dir}")
    print(f"Reports: {paths.reports_dir}")


if __name__ == "__main__":
    main()
