# PrimeTrade.ai Data Science Assignment

Comprehensive analysis of the relationship between Bitcoin market sentiment (Fear & Greed Index) and Hyperliquid trader performance.

## Project Objectives

- Clean and validate trading and sentiment datasets.
- Merge each trade with its daily market sentiment regime.
- Perform robust EDA, sentiment analysis, trader ranking, behavior analysis, and risk analytics.
- Generate statistically grounded business insights and practical recommendations.
- Produce interview-ready artifacts: notebook, modular source code, charts, and report assets.

## Project Structure

```text
PrimeTrade_Assignment/
├── data/
│   ├── historical_trader_data.csv
│   └── fear_greed_index.csv
├── notebooks/
│   └── analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── analysis.py
│   ├── visualization.py
│   └── utils.py
├── reports/
│   ├── Final_Report.pdf
│   └── Presentation.pptx
├── images/
│   ├── pnl_by_sentiment.png
│   ├── leverage_analysis.png
│   ├── trader_rankings.png
│   ├── pnl_distribution.png
│   ├── heatmap.png
│   ├── symbol_performance.png
│   └── ...
├── requirements.txt
├── README.md
└── analysis.py
```

## Setup

1. Create and activate a Python 3.11+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the full pipeline:

```bash
python analysis.py
```

4. Open the notebook for step-by-step exploration:

```bash
jupyter notebook notebooks/analysis.ipynb
```

## What the Pipeline Does

### 1) Data Cleaning

- Standardizes column names to `snake_case`.
- Validates and coerces data types for numeric features.
- Converts timestamps to UTC and derives `date`, `hour_utc`, `day_of_week`, and `month`.
- Removes duplicate rows.
- Handles missing values through robust parsing and downstream-safe defaults.
- Detects outliers using IQR and creates winsorized variants for robust stats.

### 2) Data Merge

- Merges trade-level records with daily Fear & Greed labels on `date`.
- Adds sentiment label (`sentiment_classification`) and score (`sentiment_value`) to each trade.

### 3) EDA and Analytics

- Dataset overview, missingness, dtypes, descriptive stats.
- Correlation matrix and heatmap.
- Distribution and outlier diagnostics.
- Sentiment-level profitability and win/loss breakdown.
- Trader ranking using a multi-factor score.
- Trading behavior analysis (symbol, side, direction, hourly/daily/monthly patterns).
- Risk analysis (leverage buckets, drawdown, losing streaks, tail risk, volatility).
- Advanced analysis (ANOVA, rolling trends, optional clustering and PCA).

### 4) Visualizations

Generated under `images/`:

- Bar charts
- Line/time-series charts
- Histograms
- Heatmaps
- Box plots
- Violin plots
- Scatter plots
- Pair plots
- Pie charts
- Treemap (interactive HTML)

## Output Artifacts

Generated after running `python analysis.py`:

- `outputs/merged_cleaned_data.csv`
- `outputs/data_quality_report.csv`
- `outputs/sentiment_metrics.csv`
- `outputs/trader_ranking.csv`
- `outputs/symbol_performance.csv`
- `outputs/leverage_performance.csv`
- `outputs/trend_metrics.csv`
- `outputs/business_insights.txt` (25+ insights)
- `outputs/recommendations.txt`
- Charts in `images/`
- Narrative report source: `reports/Final_Report.md`
- Presentation outline source: `reports/Presentation.md`

## Notes on PDF and PPTX

To match the requested deliverable filenames in a clean scaffold, placeholder files are created:

- `reports/Final_Report.pdf`
- `reports/Presentation.pptx`

After running analysis, convert:

- `reports/Final_Report.md` -> `reports/Final_Report.pdf`
- `reports/Presentation.md` -> `reports/Presentation.pptx`

using your preferred export workflow (Pandoc, PowerPoint, Google Slides, or Python automation).

## Key Libraries

- pandas, numpy
- matplotlib, seaborn, plotly
- scipy, scikit-learn
- jupyter, nbformat

## Coding Standards

- Python 3.11+
- PEP 8 naming and structure
- Modular reusable functions
- Docstrings and clear comments
- Error-safe parsing for timestamps and numeric columns
