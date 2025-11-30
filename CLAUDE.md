# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python-based stock selection framework that uses machine learning (tree-based models) to identify outperforming stocks based on fundamentals, technicals, and DCF analysis. The framework is designed to be universe-agnostic and reusable across different stock lists.

The project aims to support equity research competitions by automating the stock screening process and providing quantitative backing for single-stock pitches.

## Intended Architecture

Based on the project plan, the codebase should be organized into modular components:

### Core Modules (to be implemented)

- **data.py**: Data pipeline for pulling historical prices and fundamentals from APIs/datasets
- **features.py**: Feature engineering for valuation (P/E, EV/EBITDA), growth (revenue/EPS), quality (ROE, ROIC), momentum (returns, moving averages), and automated DCF calculations
- **models.py**: Model implementations including baseline (logistic/ridge regression) and primary models (XGBoost, LightGBM, Random Forest)
- **run_experiment.py**: Orchestration layer for running experiments with different universes, label definitions, and hyperparameters

### Data and Labeling Strategy

- **Labels**: Two approaches supported
  - Classification: Binary (1/0) based on whether stock outperformed sector/index by threshold over next 12 months
  - Regression: Future 12-month excess return (stock return - benchmark)
- **Features**: Target 20-40 engineered features across valuation, growth, quality/risk, momentum, and DCF anchor metrics
- **Time-based splits**: Train on historical data, validate on recent periods (no random shuffling to avoid lookahead bias)

### Workflow for Competition Use

1. **Pre-competition**: Build and validate model on historical multi-year data
2. **Case received**: Adapt universe to case constraints, generate up-to-date features as of case date
3. **Stock selection**: Run models to rank stocks, apply qualitative filters, select final pitch
4. **Support materials**: Export model features, peer comparisons, and build detailed Excel DCF for chosen stock

## Development Principles

- Keep the framework **universe-agnostic**: Should accept any stock list (TSX 60, S&P 100, sector-specific, etc.)
- Focus on **modularity and reusability**: Code should be easy to re-run with different parameters
- Prioritize **speed of execution**: Aim for hours, not days, to go from case to stock selection
- Use **time-split validation**: Never train/test with lookahead bias; respect temporal ordering
- Keep feature sets **relatively compact**: 20-40 features is the target to avoid overfitting on small universes

## Technology Stack

- **Python**: Primary language
- **pandas**: Data manipulation
- **scikit-learn**: Baseline models, preprocessing, evaluation
- **XGBoost/LightGBM**: Primary gradient boosted tree models
- **Excel**: Final DCF models for pitch decks (outside this codebase)

## Key Modeling Considerations

- **Automated DCF as a feature**: Generate rough intrinsic value estimates programmatically as model input; detailed hand-built DCF comes later for the chosen stock
- **Ensemble approach**: Compare multiple model types (boosted trees, random forests, linear baselines) before selecting best performer
- **Feature importance tracking**: Always output which features drive predictions to support investment narrative
- **Export capabilities**: Framework should output ranked lists, comparison tables, and key metrics to CSV/Excel for deck creation
