You’re best off building a compact, reusable **Python stock‑selection framework** that can wrap around a traditional single‑name pitch: a tree‑based classification/regression model that uses fundamentals, technicals, and a DCF anchor to pick one stock and provide inputs to your deck and Excel model.

## Overall project shape

- Use **Python (pandas, scikit‑learn, XGBoost/LightGBM)** as your main stack; this is industry‑standard for equity quants and gives you room to experiment without being too slow to build.  
- Treat the model as a **reusable research project**: universe‑agnostic code that you can point at different stock lists depending on the case, with clear modules for data, features, models, and reporting.

***

## Model design

### Universe and labeling

- For the competition, start with a **flexible universe**: you can plug in, e.g., a curated list (TSX 60, S&P 100, sector list, etc.) once you see the case.  
- For each stock and each historical “as‑of” date (quarterly or yearly), build a label such as:  
  - **Classification**: 1 if the stock outperformed its sector or a broad index over the next 12 months by more than X%, 0 otherwise.  
  - **Regression**: future 12‑month excess return (stock return minus benchmark).

You can keep both: a classifier for “pick / don’t pick” and a regressor for “how much alpha.”

### Features

Use features you can usually get from common datasets (price + fundamentals):

- **Valuation**  
  - P/E, forward P/E (if available).  
  - EV/EBITDA, EV/Sales.  
  - Price/book, free‑cash‑flow yield.

- **Growth**  
  - 1‑ and 3‑year revenue and EPS growth.  
  - Trend in margins (change in operating margin / gross margin).

- **Quality & risk**  
  - ROE, ROIC.  
  - Leverage metrics (Debt/Equity, Debt/EBITDA).  
  - Earnings volatility (stdev of EPS growth or margins over a few years).

- **Momentum / technicals**  
  - 6‑ and 12‑month total return relative to benchmark.  
  - Simple moving‑average signals (price vs 200‑day MA).  
  - Volume trend (optional).

- **DCF anchor feature (for experimentation)**  
  - For each stock, run a **very rough DCF** with generic assumptions (e.g., normalize starting FCF, apply simple growth/decay, constant discount rate) to compute intrinsic value.  
  - Turn that into a feature like “DCF upside %” = (intrinsic value ÷ current price − 1).  
  - Later, for your final chosen name, you’ll replace this with a **hand‑built Excel DCF** for the deck, but the rough automated version can be a signal in the model.

### Model architectures

Experiment within a controlled set:

- **Baseline**:  
  - Logistic regression / ridge regression for sanity checks and interpretability.

- **Primary experimental models**:  
  - Gradient Boosted Trees (XGBoost, LightGBM, or sklearn’s HistGradientBoosting).  
  - Random Forest for robustness checks.

Keep the feature set relatively small (20–40 engineered features) and focus experiments on:

- Different label definitions (outperformance thresholds, horizons).  
- Different feature subsets (e.g., “quality + value”, “value + momentum”, “all”).  
- Hyperparameters for the boosted trees.

***

## How it “does as much as it can”

For the **competition workflow**:

1. **Pre‑competition build (December)**  
   - Build and validate the model using historical data over multiple years.  
   - Produce summary stats you can show in a slide:  
     - Performance of top‑quintile vs universe.  
     - Confusion matrix or hit‑rate for “outperformers.”  
     - Feature importance (what generally drives success).

2. **When you receive the case**  
   - Read constraints: if they point you to a sector/index, feed that universe into your framework.  
   - Generate **up‑to‑date features** as of the case date for all allowed stocks.  
   - Run your best model(s) to produce, for each stock:  
     - Predicted probability of outperformance.  
     - Predicted excess return.  
     - Model‑driven composite score.

3. **Stock selection**  
   - Take the top ~5 by model score.  
   - Apply **quick qualitative filters** manually: business you can understand, not obviously unpitchable (e.g., massive litigation you can’t underwrite).  
   - Pick **one primary stock** as your pitch name.

4. **Support to DCF and deck**  
   - Use your Python framework to:  
     - Export key model features for your chosen stock (e.g., “cheap vs peers on EV/EBITDA, strong ROIC, positive momentum”).  
     - Generate comparison tables vs peers (for slide fodder).  
   - Build the detailed **Excel DCF** for that stock using the case information; tie narrative back to the signals the model liked (e.g., high ROIC and improving margins).

Outside the competition, you can use the same pipeline to rank any universe and run periodic “idea screens.”

***

## Minimal project plan (lean, given limited time)

### Week 1 (short, 3–4 focused sessions)

- Decide on:  
  - Benchmark (e.g., S&P 500 or sector index).  
  - Look‑ahead horizon (12 months is good).  
- Build a basic data pipeline:  
  - Pull prices and fundamentals for a manageable universe historically.  
  - Compute a first pass of features.  
- Implement label construction and basic train/test splits by time.

### Week 2

- Train baseline logistic / linear models.  
- Implement Gradient Boosted Trees and Random Forests.  
- Run **simple time‑split validation** (train on early years, test on recent).  
- Record metrics and store them in a notebook you can later convert to slides.

### Week 3

- Add the **rough automated DCF feature** and see if it improves performance.  
- Clean up code into modules (data.py, features.py, models.py, run_experiment.py) so you can quickly adapt to the actual case universe.  
- Add simple reporting functions (export ranked list and basic feature summary for each stock to CSV/Excel).

### Week 4 (buffer)

- Dry‑run: pretend you got a case, run the framework on a chosen universe, pick a stock, and see how long the workflow takes end‑to‑end (aim for a few hours, not days).  
- Refine anything that felt slow or brittle.

***

If you want, the next step can be: pick a default universe (e.g., S&P 100  to start), and a concrete feature list + rough database/API plan can be laid out, including example data schema and pseudo‑code for one pipeline run.