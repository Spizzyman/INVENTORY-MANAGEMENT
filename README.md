# Machine Learning Demand Forecasting for Retail Inventory Optimization

An end-to-end empirical pipeline evaluating whether machine learning and deep learning models deliver superior demand forecasting accuracy compared to classical statistical baselines—and whether those accuracy gains translate into measurable inventory cost savings under a Newsvendor optimization framework.

## Project Overview
* **Dataset:** [Kaggle M5 Forecasting Competition](https://www.kaggle.com/c/m5-forecasting-accuracy) (Walmart daily retail unit sales across California, Texas, and Wisconsin).
* **Sampling Design:** Stratified random sample of 500 product series balanced across High-volatility (`CV > 1.0`) and Low-volatility demand strata and proportional across product departments (`Foods`, `Hobbies`, `Household`).
* **Models Benchmarked:**
  * **Classical Statistical Baselines:** Exponential Smoothing (`ETS`), Seasonal ARIMA (`auto_arima`)
  * **Machine Learning & Deep Learning:** Global `XGBoost` Regressor, Two-Layer `LSTM` Neural Network
* **Validation Framework:** 5-fold expanding-window (rolling origin) cross-validation with a 28-day forecast horizon and strict leakage prevention (`random_state=42`).
* **Economic & Statistical Evaluation:**
  * Newsvendor holding and stockout cost simulation (USD) across Conservative, Base Case, and Aggressive scenarios.
  * Non-parametric hypothesis testing (Wilcoxon signed-rank and Mann-Whitney U tests) across predictive accuracy ($H_1$), inventory cost savings ($H_2$), and volatility moderation ($H_3$).

## Key Results & Findings

**XGBoost** ranked 1st across every statistical and financial metric, outperforming both classical baselines and the deep learning model:

| Model | Mean RMSE | Mean MAE | Mean MAPE (%) | Conservative Cost (USD) | Base Case Cost (USD) | Aggressive Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **5.33** | **2.54** | **47.11%** | **$2,042.86** | **$2,553.55** | **$3,404.68** |
| **ETS** | 7.37 | 3.66 | 74.32% | $2,554.00 | $3,192.46 | $4,256.53 |
| **SARIMA** | 7.51 | 3.67 | 73.95% | $2,964.13 | $3,705.14 | $4,940.10 |
| **LSTM** | 16.52 | 9.16 | 140.75% | $7,109.92 | $8,887.28 | $11,849.37 |

* **Predictive Accuracy ($H_1$):** XGBoost reduced Mean RMSE by **27.6%** compared to ETS (`5.33` vs. `7.37`) and **29.0%** compared to SARIMA (`5.33` vs. `7.51`), with Wilcoxon signed-rank confirmation ($W = 15,088.0, p = 0.0018$).
* **Economic Cost Savings ($H_2$):** Under the Base Case Newsvendor scenario, XGBoost lowered total expected inventory costs to **$2,553.55**—saving **$638.91 (20.0%)** over ETS and **$1,151.59 (31.1%)** over SARIMA ($W = 15,720.0, p = 0.0081$).
* **Volatility Moderation ($H_3$):** Cost savings differed significantly across demand volatility strata (Mann-Whitney $U = 6,823.0, p = 0.0046$), while LSTM struggled on sparse, intermittent retail series without large-scale pre-training.

### Visual Highlights
![Mean RMSE by Model](CHARTS/Chart1_RMSE_AllSeries.png)
![Total Inventory Cost Base Case](CHARTS/Chart3_TotalCost_BaseCase.png)
![Sensitivity Analysis Across Cost Scenarios](CHARTS/Chart5_SensitivityAnalysis.png)

## Repository Structure
* `inventory-management-rework.ipynb` — Complete, reproducible Kaggle notebook covering memory optimization, stratified sampling, feature engineering, model training, Newsvendor cost modeling, and hypothesis testing.
* `TABLES/` — Generated result tables (`Table1`–`Table8` and `series_sample.csv`) containing accuracy metrics, rankings, scenario costs, and statistical test results.
* `CHARTS/` — 300-DPI diagnostic visualizations (`Chart1`–`Chart8`) comparing model errors, cost distributions, sensitivity curves, and sample forecast trajectories.
* `requirements.txt` — Python package dependencies for reproducing the pipeline.

## How to Reproduce
1. Clone this repository and install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `sales_train_validation.csv`, `calendar.csv`, and `sell_prices.csv` from the Kaggle M5 Forecasting dataset and place them in your working directory (or update `INPUT_DIR` in the notebook).
3. Run all cells in `inventory-management-rework.ipynb` sequentially.

---

## Author

**Mosopefoluwa Adedeji** — *TheAnalyst Team*  
Data Analytics & Machine Learning | Retail Demand Forecasting & Inventory Optimization

![TheAnalyst Signature](assets/TheAnalyst%20Signature.png)

[![GitHub](https://img.shields.io/badge/GitHub-Spizzyman-181717?style=flat&logo=github)](https://github.com/Spizzyman)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/spizzytheanalyst/)