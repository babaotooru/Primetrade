# PrimeTrade.ai Assignment Presentation (10-12 slides)

## Slide 1: Title
Sentiment vs Hyperliquid Trader Performance

## Slide 2: Objective and Dataset
- Fear & Greed Index + 211k+ trade records

## Slide 3: Data Cleaning Pipeline
- Missing data, duplicates, timestamp conversion, outlier handling

## Slide 4: EDA Overview
- Distribution, correlations, activity patterns

## Slide 5: Sentiment Analysis
- Avg/median PnL, win/loss rates by sentiment

## Slide 6: Trader Rankings
- Multi-factor rank score and consistency

## Slide 7: Trading Behavior
- Symbol, direction, hourly, daily trends

## Slide 8: Risk Analysis
- Drawdown, leverage buckets, losing streaks

## Slide 9: Advanced Analytics
- ANOVA, rolling trends, clustering/PCA

## Slide 10: Top Insights
- Highest average PnL appears in Greed with avg_pnl=87.8949.
- Lowest average PnL appears in nan with avg_pnl=2.6597.
- Most active sentiment bucket by trade count is Fear.
- Best median PnL sentiment is Greed.
- Highest win-rate sentiment is Extreme Greed.
- Top-ranked trader is 0x75f7eeb85dc639d5e99c78f95393aa9a5f1170d4 with rank_score=0.845.
- Top-ranked trader total PnL is 379095.41 over 9893 trades.
- Top-ranked trader win rate is 81.09%.

## Slide 11: Recommendations
- Traders: Reduce position size when sentiment is in historically weak PnL regimes.
- Traders: Favor time windows with stronger historical average PnL and win rate.
- Traders: Use leverage caps tied to rolling drawdown state.
- Portfolio Managers: Allocate capital dynamically based on sentiment-adjusted symbol expectancy.
- Portfolio Managers: Enforce minimum consistency score for trader capital assignment.
- Portfolio Managers: Penalize strategies with high downside tail risk despite positive mean returns.

## Slide 12: Implementation Roadmap
- Deploy sentiment-aware execution and risk controls