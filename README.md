# Machine Learning Demand Forecasting for Retail Inventory Optimization

An end-to-end empirical pipeline evaluating whether machine learning and deep learning models deliver superior demand forecasting accuracy compared to classical statistical baselines—and whether those accuracy gains translate into measurable inventory cost savings under a Newsvendor optimization framework.

## Project Overview
* **Dataset:** [Kaggle M5 Forecasting Competition](https://www.kaggle.com/c/m5-forecasting-accuracy) (Walmart daily retail unit sales across California, Texas, and Wisconsin).
* **Sampling Design:** Stratified random sample of product series balanced across High-volatility (`CV > 1.0`) and Low-volatility demand strata and proportional across product departments (`Foods`, `Hobbies`, `Household`).
* **Models Benchmarked:**
  * **Classical Statistical Baselines:** Exponential Smoothing (`ETS`), Seasonal ARIMA (`auto_arima`)
  * **Machine Learning & Deep Learning:** Global `XGBoost` Regressor, `LSTM` Neural Network
* **Validation Framework:** 5-fold expanding-window (rolling origin) cross-validation with a 28-day forecast horizon and strict leakage prevention (`random_state=42`).
* **Economic & Statistical Evaluation:**
  * Newsvendor holding and stockout cost simulation (USD) across Conservative, Base Case, and Aggressive scenarios.
  * Non-parametric hypothesis testing (Wilcoxon signed-rank and Mann-Whitney U tests) across predictive accuracy ($H_1$), inventory cost savings ($H_2$), and volatility moderation ($H_3$).

## Repository Structure
* `inventory-management-rework.ipynb` — Complete, reproducible Kaggle notebook covering memory optimization, stratified sampling, feature engineering, model training, Newsvendor cost modeling, and hypothesis testing.
* `TABLES/` — Generated result tables (`Table1`–`Table8` and `series_sample.csv`) containing accuracy metrics, rankings, scenario costs, and statistical test results.
* `CHARTS/` — 300-DPI diagnostic visualizations (`Chart1`–`Chart8`) comparing model errors, cost distributions, sensitivity curves, and sample forecast trajectories.
* `IM Rework.docx` — Full Chapter 4 empirical analysis and findings report.

## How to Reproduce
1. Clone this repository and install the required Python packages:
   ```bash
   pip install -r requirements.txt