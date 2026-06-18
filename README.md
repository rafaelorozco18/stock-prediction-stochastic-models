# Stock Price Prediction Without a Crystal Ball — Stochastic Models & Monte Carlo

> **Academic Project · Universidad Externado de Colombia · Valoración de Activos — 2026**  
> Rafael Orozco · Kevin Nieto · Nicolás Corzo  
> Team name: *J.P Boff Morgan*

**[🚀 Live Streamlit App](#)** ← *(add link)*

---

## Overview

A quantitative equity analysis tool that answers a real client brief: *Don Rigoberto needs a data-driven investment recommendation for 4 US stocks across 4 sectors — with no promises, only scenarios backed by empirically validated models.*

The app compares three stochastic pricing models — **GBM**, **Heston** (stochastic volatility), and **Merton** (jump-diffusion) — using multi-seed Monte Carlo backtesting to robustly select the best-fit model per asset, then projects 21-day price paths with P5/P50/P95 percentile bands.

---

## Stocks Analyzed

| Ticker | Sector | Rationale |
|---|---|---|
| **NVDA** | Technology | High sensitivity to AI growth expectations |
| **AMZN** | Consumer Discretionary | Sensitive to economic cycle and consumer spending |
| **JPM** | Financial | Exposed to rates, credit, and regulatory events |
| **XOM** | Energy | Defensive profile, correlated to crude oil prices |

---

## Models

### 1. Geometric Brownian Motion (GBM)

$$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t \implies S_{t+\Delta t}=S_t\exp\!\left[\left(\mu-\tfrac{1}{2}\sigma^{2}\right)\Delta t+\sigma\sqrt{\Delta t}\,Z_t\right]$$

Calibration: $\mu = \bar{r} \cdot 252$, $\sigma = \text{std}(r) \cdot \sqrt{252}$. Assumes constant volatility and normally distributed returns.

### 2. Heston (Stochastic Volatility)

$$dS_t = \mu S_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S, \quad dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v$$

Captures time-varying volatility and the mean-reversion of variance. Parameters $\kappa$, $\theta$, $\xi$, $\rho$ calibrated from rolling variance history.

### 3. Merton Jump-Diffusion

$$dS_t = \mu S_t\,dt + \sigma S_t\,dW_t + J_t\,S_t\,dN_t$$

Adds a Poisson jump process ($\lambda$ jumps/year) on top of diffusion. Jump size $J \sim N(\mu_J, \sigma_J^2)$ calibrated from returns beyond $3\sigma$.

---

## Methodology

### Step 1 — Statistical Diagnostics
Before choosing any model, return series are validated empirically:
- **Jarque-Bera (JB):** normality test — if $p < 0.05$, reject normality → GBM is handicapped from the start
- **Augmented Dickey-Fuller (ADF):** stationarity of returns — if $p < 0.05$, moment-based calibration is valid
- **Jump counting:** days with $|r_t - \bar{r}| > 3\sigma$ — if frequent, justifies a Merton component

**Consistent finding across the 4 assets:** normality is rejected ($p_{JB} \approx 0$), returns are stationary ($p_{ADF} < 0.05$), and 0.8%–2% of trading days show jump-like behavior.

### Step 2 — Multi-Seed Backtesting
The model selection doesn't rely on a single Monte Carlo run. For each asset:
1. Split: training period / last 21 days (test)
2. Calibrate all 3 models on training data
3. Run **10 independent seeds × N simulations per seed** for each model
4. Compute **mean RMSE ± std across seeds**
5. Select winner by minimum mean RMSE — a model that wins consistently across seeds, not by lucky randomness

```python
SEEDS_BACKTEST = [1, 7, 42, 100, 333, 777, 1234, 2024, 8888, 9999]
```

### Step 3 — 21-Day Projection
The winning model per asset runs 5,000 simulations forward, producing:
- **P5 / P50 / P95** price percentile bands
- **P(price falls)** — probability of ending below today's price
- **P(gain > 5%)** — probability of meaningful upside
- **Return/risk score** (expected return / uncertainty amplitude)

---

## Results & Portfolio Recommendation

Suggested allocation for a **moderate-to-aggressive profile** (based on multi-seed RMSE results and projection metrics):

| Asset | Weight | Rationale |
|---|---|---|
| **JPM** | 40% | Best return/risk balance + lowest projection amplitude |
| **NVDA** | 30% | Highest expected return; amplitude is the price of opportunity |
| **AMZN** | 15% | Consumer exposure, sector diversification |
| **XOM** | 15% | Defensive, low correlation with tech and financial sectors |

> *"Don Rigoberto, we can't promise you the future price, but we can show you reasonable scenarios. In investing, peace of mind doesn't come from guessing — it comes from understanding the risk."*

---

## App Features

The Streamlit app (8 tabs) covers:
1. **Historical prices** — 2 years of adjusted daily data via `yfinance`
2. **Log returns** — daily and annualized statistics
3. **Diagnostics** — JB and ADF test results with interpretation
4. **Monte Carlo simulations** — visualize 80 random paths vs. observed prices
5. **Multi-seed RMSE** — grouped bar chart with error bars + boxplots per model
6. **21-day projection** — price fan chart + final-day price distribution histogram
7. **Consolidated results** — downloadable CSV tables
8. **Investment recommendation** — best return, lowest risk, best balance metrics

---

## Tech Stack

`Python` · `Streamlit` · `yfinance` · `NumPy` · `SciPy` · `statsmodels` · `Plotly` · `Pandas`

---

## Project Structure

```
stock-prediction-stochastic-models/
├── README.md
├── app.py                                          # Full Streamlit application
├── Taller_Defi_Streamlit_FINAL_v2.ipynb           # Analysis notebook (static version)
└── requirements.txt
```

### Installation & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Limitations

- Model parameters calibrated on a 2-year historical window — structural breaks (macro shocks, earnings, regulation) can invalidate projections
- RMSE backtesting reflects past performance in a specific recent window; not a guarantee of future accuracy
- Heston and Merton parameters estimated from moment conditions, not maximum-likelihood — approximations in small samples

---

*Universidad Externado de Colombia · Valoración de Activos · Mayo 2026*
