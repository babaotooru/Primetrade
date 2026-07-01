# PrimeTrade.ai Assignment - Final Report

## 1. Introduction
This report analyzes the relationship between Bitcoin market sentiment (Fear & Greed Index) and Hyperliquid trader performance.

## 2. Objectives
- Quantify sentiment-performance relationships
- Profile trader behavior and risk
- Propose practical strategy and platform recommendations

## 3. Methodology
- Data cleaning and quality validation
- Date-based sentiment-trade merge
- EDA, sentiment analysis, trader ranking, behavior and risk analytics
- Statistical testing and trend analysis

## 4. Data Cleaning
- Standardized column names to snake_case
- Converted timestamps to UTC and extracted date/hour/day/month fields
- Removed duplicate rows
- Coerced numeric fields and handled parse errors as NaN
- Flagged outliers using IQR and winsorized key features for robust estimates

## 5. EDA and Statistical Findings
- ANOVA p-value across sentiment groups: 0.000000
- Max drawdown (daily PnL): 0.00
- Longest losing streak: 268
- Sharpe-like ratio: 11.760
- Sortino-like ratio: nan

## 6. Business Insights (Top 25)
1. Highest average PnL appears in Greed with avg_pnl=87.8949.
2. Lowest average PnL appears in nan with avg_pnl=2.6597.
3. Most active sentiment bucket by trade count is Fear.
4. Best median PnL sentiment is Greed.
5. Highest win-rate sentiment is Extreme Greed.
6. Top-ranked trader is 0x75f7eeb85dc639d5e99c78f95393aa9a5f1170d4 with rank_score=0.845.
7. Top-ranked trader total PnL is 379095.41 over 9893 trades.
8. Top-ranked trader win rate is 81.09%.
9. Top-ranked trader average leverage proxy is 6.45.
10. Median rank score among top cohort is 0.537.
11. Best symbol by total PnL is @107.
12. Worst symbol by total PnL is TRUMP.
13. Highest symbol win rate is @152.
14. Best trading hour by avg PnL is UTC 3:00.
15. Weakest trading hour by avg PnL is UTC 10:00.
16. Best direction/event by total PnL is Close Short.
17. Most loss-prone direction/event by total PnL is Liquidated Isolated Short.
18. Best leverage bucket by avg PnL is 5-10x.
19. Highest win-rate leverage bucket is 1-3x.
20. Most active leverage bucket is <=1x.
21. Maximum drawdown measured on daily PnL is 0.00.
22. Longest losing streak is 268 trades.
23. Sharpe-like ratio is 11.760 and Sortino-like ratio is nan.
24. Extreme downside (1st percentile trade PnL) is -140.77.
25. Extreme upside (99th percentile trade PnL) is 1023.32.

## 7. Recommendations
- Traders: Reduce position size when sentiment is in historically weak PnL regimes.
- Traders: Favor time windows with stronger historical average PnL and win rate.
- Traders: Use leverage caps tied to rolling drawdown state.
- Portfolio Managers: Allocate capital dynamically based on sentiment-adjusted symbol expectancy.
- Portfolio Managers: Enforce minimum consistency score for trader capital assignment.
- Portfolio Managers: Penalize strategies with high downside tail risk despite positive mean returns.
- Risk Teams: Set hard alerts for multi-trade losing streak thresholds.
- Risk Teams: Track leverage-bucket VaR and trigger de-risking above risk budget.
- Risk Teams: Use 1st percentile PnL as an operational stress limit in position governance.
- Platform: Surface sentiment context and historical conditional stats in execution UI.
- Platform: Add per-trader risk dashboards including drawdown and concentration metrics.
- Platform: Flag abnormal behavior clusters for manual compliance/risk review.
- AI Strategy: Train regime-aware models (fear/greed + volatility + time-of-day features).
- AI Strategy: Use probabilistic forecasts for PnL direction and size before trade placement.
- AI Strategy: Continuously retrain and monitor drift by sentiment regime and symbol.

## 8. Conclusion
Sentiment-aware risk controls and trader-specific governance can improve risk-adjusted profitability in crypto derivatives markets.