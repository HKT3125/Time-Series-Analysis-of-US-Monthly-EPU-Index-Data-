# US Monthly Economic Policy Uncertainty (EPU) Index — Time Series Analysis & Forecasting

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Time%20Series-4B8BBE)
![ARCH/GARCH](https://img.shields.io/badge/ARCH-Volatility%20Modeling-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

An end-to-end econometric time series analysis and 12-month forecasting study of the **US News-Based Economic Policy Uncertainty (EPU) Index** (`1900–2025`, 1,505 monthly observations). The project combines rigorous **data quality auditing**, **leakage-free EDA & stationarity testing**, **multi-model mean forecasting** (`SES`, `Holt-Winters`, `STL + ARIMA`, `ARIMA`, `SARIMA`), **GARCH(1,1) volatility modeling**, and a transparent **error diagnosis under an unprecedented 2025 policy shock**.

---

## 1. Business & Analytical Motivation

The **Economic Policy Uncertainty (EPU) Index** — developed by Baker, Bloom, and Davis ([policyuncertainty.com](https://www.policyuncertainty.com/)) — measures policy-related economic uncertainty from the scaled frequency of articles in leading US newspapers discussing *economic*, *policy*, and *uncertainty* topics (historical baseline ≈ `100`).

Elevated EPU is closely linked to delayed corporate investment, reduced hiring, and heightened financial market volatility. Modeling both its **expected level (mean)** and **conditional risk (volatility)** supports macroeconomic risk monitoring, portfolio stress testing, and policy impact analysis.

![US Monthly EPU Historical Timeline (1900–2025)](reports/figures/01_epu_timeline_1900_2025.png)

---

## 2. Dataset & Methodology

- **Source:** [Economic Policy Uncertainty — Historical News-Based US EPU Index](https://www.policyuncertainty.com/) (`data/raw/US_Policy_Uncertainty_Data.xlsx`)
- **Coverage:** `1900-01` to `2025-05` (**1,505 monthly observations**, 0 missing values, 0 duplicates, 0 missing months)
- **Chronological Split (Zero Data Leakage):**
  - **Train:** `1900-01` → `2024-05` (1,493 months) — mean `92.29`, std `47.19`, 99th percentile `252.71`
  - **Test:** `2024-06` → `2025-05` (12 months) — mean `284.26`, std `197.09`, peak **`725.03`** (April 2025)

### End-to-End Pipeline
1. **Data Quality Audit:** Schema, completeness, uniqueness, domain validation, continuous calendar check (`asfreq('MS')`), and IQR/Z-score outlier inspection (retaining genuine historical crises).
2. **Exploratory Data Analysis (Train Only):** Crisis timeline, rolling 12-month volatility, calendar seasonality, decade structural drift, and robust **STL decomposition** (`Trend strength = 0.734`, `Seasonal strength = 0.088`).
3. **Stationarity & Diagnostics (Train Only):** Dual **ADF + KPSS** tests confirming non-stationarity at `d = 0` and clean stationarity at `d = 1` (`ADF p < 0.001`, `KPSS p = 0.10`), plus ACF/PACF, Ljung-Box, and **ARCH-LM** tests.
4. **Mean Forecasting Benchmark:** Simple Exponential Smoothing (`SES`), Holt-Winters (`Additive` & `Multiplicative`), `STL + ARIMA(5,1,1)`, AIC-selected `ARIMA(5,1,1)`, and converged stationary `SARIMA(1,1,1)(0,1,1,12)`.
5. **Volatility & Risk Modeling:** `GARCH(1,1)` with **Student-t** innovations fitted to `SARIMA` residuals to build **dynamic, time-varying 95% confidence intervals**.

---

## 3. Key Results

### Out-of-Sample 12-Month Benchmark (`2024-06` to `2025-05`)

| Model | MAE | RMSE | MAPE (%) | Notes |
|---|---:|---:|---:|---|
| **`ARIMA(5, 1, 1)`** | **147.33** | 230.42 | **36.39%** | Lowest MAE & MAPE; passes Ljung-Box white-noise test (`p = 0.461`) |
| **`STL + ARIMA(5, 1, 1)`** | 153.00 | **229.66** | 39.88% | Marginally lowest RMSE (`-0.76` pts vs. ARIMA) |
| **`SARIMA(1,1,1)(0,1,1,12)`** | 156.96 | 243.40 | 38.64% | Lowest state-space AIC (`13,711.0`); paired with `GARCH(1,1)` for dynamic CI |
| **Holt-Winters (Additive)** | 159.20 | 246.07 | 38.99% | Captures level + weak additive seasonality |
| **Holt-Winters (Multiplicative)** | 160.64 | 247.05 | 39.61% | Slightly higher error than additive variant |
| **SES (Baseline)** | 161.20 | 246.40 | 39.91% | Flat level benchmark (`125.81`) |

![Model Comparison and 12-Month Forecasts](reports/figures/05_model_comparison_forecast.png)

### Volatility & Risk Insights (`SARIMA + GARCH(1,1)`)
- **Strong Conditional Heteroskedasticity:** ARCH-LM test on `SARIMA` residuals yields `stat = 284.20` (`p = 9.70e-54`), proving volatility clustering.
- **Persistent, Heavy-Tailed Risk:** `GARCH(1,1)` with Student-t innovations estimates volatility persistence $\alpha_1 + \beta_1 = 0.9991$ ($\alpha_1 = 0.077$, $\beta_1 = 0.922$) and degrees of freedom $\nu = 5.39$ (confirming fat tails).
- **Clear Modeling Role:** Adding `GARCH(1,1)` does **not** alter `SARIMA`'s point forecast; instead, it adjusts the **95% confidence bands dynamically** based on current turbulence.

![SARIMA vs SARIMA+GARCH Volatility and Confidence Intervals](reports/figures/04_sarima_garch_volatility_ci.png)

---

## 4. Limitations & Honest Error Diagnosis

Looking strictly at the aggregate 12-month metrics (**MAE = `147.33`**, **MAPE = `36.39%`** — only ~8.6% better than the flat `SES` baseline), **these static univariate models are NOT sufficiently accurate for standalone long-horizon forecasting**. Diagnosing *why* reveals four important analytical lessons:

### 1. Unprecedented Exogenous Shock in the Test Window (Regime Break)
Splitting the 12-month test set for `ARIMA(5,1,1)` separates normal behavior from the shock regime:

| Test Sub-Period | Macro Context | `ARIMA(5,1,1)` MAE | Assessment |
|---|---|---:|---|
| **`2024-06` → `2024-10`** (5 months) | Pre-election normal regime (EPU `109–145`) | **14.81** (~11% MAPE) | **Accurate** (well below Train `std = 47.2`) |
| **`2024-11` → `2025-05`** (7 months) | US Election + 2025 tariff/policy shock (peak **`725.03`** in Apr 2025) | **241.99** | **Severe under-prediction** (single shock dominates total error) |

April 2025 (`725.03`) is the **highest monthly reading in 125 years** — nearly **3×** the historical 99th percentile (`252.7`). No univariate model trained solely on history up to May 2024 can foresee an abrupt political/tariff shock 11 months ahead.

### 2. Static Multi-Step Horizon vs. Real-Time Updating
Generating a static 12-step forecast freezes the model's information set at May 2024, preventing it from adapting once EPU jumped to `225.05` in November 2024.

### 3. Univariate Scope (Missing Macro & Market Drivers)
EPU spikes are driven by external financial stress, monetary policy shifts, and political cycles that cannot be inferred from historical EPU alone.

### 4. 125-Year Structural Heterogeneity & Single Holdout Split
Training from `1900` mixes pre-modern eras (World Wars, gold standard, print-era media) with modern financial markets, pulling the long-run baseline downward. Furthermore, evaluating on a single holdout year dominated by a tail event understates typical cycle accuracy.

---

## 5. Planned Next Improvements (Roadmap)

- [ ] **Modern-Era Exogenous Modeling (`SARIMAX`, `1990–2025`):** Refocus on the modern structural regime (425 months) and incorporate lagged macro/financial drivers (`VIXCLS`, `FEDFUNDS`, `T10Y2Y`, `UNRATE`, `CPI YoY`) plus US election-cycle indicators for **explanatory inference** and **macro scenario stress testing**.
- [ ] **Rolling 1-Step-Ahead & Time-Series Cross-Validation:** Benchmark models across multiple expanding-window folds and measure adaptation speed during crises.
- [ ] **Variance Stabilization:** Evaluate `log(EPU)` transformations to mitigate right-skewness and scale-dependent heteroskedasticity.

---

## 6. Project Structure & How to Run

```text
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/
│       └── US_Policy_Uncertainty_Data.xlsx
├── notebooks/
│   └── 01_us_epu_time_series_analysis.ipynb
└── reports/
    └── figures/
        ├── 01_epu_timeline_1900_2025.png
        ├── 02_eda_volatility_seasonality.png
        ├── 03_stl_decomposition.png
        ├── 04_sarima_garch_volatility_ci.png
        └── 05_model_comparison_forecast.png
```

### Quick Start
```bash
git clone https://github.com/HKT3125/Time-Series-Analysis-of-US-Monthly-EPU-Index-Data-.git
cd Time-Series-Analysis-of-US-Monthly-EPU-Index-Data-
pip install -r requirements.txt
jupyter notebook notebooks/01_us_epu_time_series_analysis.ipynb
```

---

## References
- Baker, S. R., Bloom, N., & Davis, S. J. (2016). *Measuring Economic Policy Uncertainty*. The Quarterly Journal of Economics, 131(4), 1593–1636. Data available at [policyuncertainty.com](https://www.policyuncertainty.com/).
