# Forecasting Indian Headline CPI: Services, Housing, and Commodity Shocks vs. Traditional Models

This project develops an applied econometric pipeline to forecast the Indian Headline Consumer Price Index (CPI). It evaluates traditional benchmark models against proposed models that incorporate services, housing, and external macroeconomic shocks (proxied by the USD/INR exchange rate, repo rate, money supply, trade balance, and forex reserves).

## Project Structure
- `data/raw/`: Directory containing raw `.xlsx` datasets from the RBI DBIE and FRED (Federal Reserve Economic Data). The USD/INR exchange rate is sourced from **DEXINUS.xlsx** (FRED daily series), all other macro series from the RBI DBIE.
- `data/processed_data.csv`: The combined, aligned, and interpolated monthly panel data from Jan 2015 to Dec 2025.
- `src/`: Contains all the Python modules for the MVP pipeline.
  - `data_prep.py`: Cleans and merges multiple Excel/CSV files into a unified monthly dataset.
  - `eda.py`: Performs Exploratory Data Analysis, generating line plots and ACF/PACF charts.
  - `tests.py`: Conducts Augmented Dickey-Fuller (ADF) tests for unit roots and Johansen tests for cointegration.
  - `models.py`: Fits and evaluates the four core econometric models on a Train/Test split.
  - `forecast.py`: Uses the full dataset to generate out-of-sample forecasts up to 2035 with 95% confidence intervals.
- `results/`: Directory containing generated plots, summaries, and textual reports (stationarity, cointegration, model evaluation).
- `main.py`: The master execution script that runs the entire pipeline end-to-end.

## Dependencies
- `pandas` (Data manipulation)
- `numpy` (Numerical computing)
- `statsmodels` (Econometric modeling, VAR, VECM, ADF, ARDL, ARMAX)
- `matplotlib` (Data visualization)
- `scikit-learn` (Metrics calculation like RMSE, MAE)
- `openpyxl`, `xlrd` (Excel parsing)

### Setup Virtual Environment
It is recommended to use a Python virtual environment to manage dependencies cleanly.

**1. Create the virtual environment:**
```bash
python -m venv venv
```

**2. Activate the virtual environment:**
- On **Windows**:
  ```bash
  venv\Scripts\activate
  ```
- On **macOS/Linux**:
  ```bash
  source venv/bin/activate
  ```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
# or manually:
pip install pandas numpy statsmodels arch matplotlib scikit-learn openpyxl xlrd
```

## How to Run the Analysis

### Option 1: Automated Pipeline
To execute the complete pipeline automatically, simply run the master script from the root directory:
```bash
python main.py
```
This will sequentially read the raw data, process it, evaluate the models, generate forecasts, and output all reports and plots to the `results/` folder.

### Option 2: Step-by-Step Manual Execution
If you prefer to review the outputs of each stage individually or debug specific sections, you can execute the modules sequentially from the `src/` directory:

1. **Data Preparation**: Clean and align all raw `.xlsx` and `.csv` files.
   ```bash
   python src/data_prep.py
   ```
   *Output: `data/processed_data.csv`*

2. **Exploratory Data Analysis (EDA)**: Generate summary statistics, line plots, and ACF/PACF charts.
   ```bash
   python src/eda.py
   ```
   *Outputs: `results/summary_statistics.csv`, `results/variable_line_plots.png`, `results/cpi_acf_pacf.png`*

3. **Stationarity & Cointegration Tests**: Run ADF and Johansen tests.
   ```bash
   python src/tests.py
   ```
   *Output: `results/stationarity_cointegration_report.txt`*

4. **Model Evaluation**: Train the VAR, ARDL, and ARDL+Controls models on a split dataset and calculate RMSE/MAE.
   ```bash
   python src/models.py
   ```
   *Output: `results/model_evaluation_report.txt`*

5. **Forecasting**: Train on the full dataset and generate 10-year forecasts with 95% confidence intervals.
   ```bash
   python src/forecast.py
   ```
   *Output: `results/cpi_forecasts.png`*

## Econometric Theory

### Stationarity and Cointegration
Macroeconomic variables are rarely stationary. We use the **Augmented Dickey-Fuller (ADF) Test** to check for unit roots. If variables are $I(1)$ (stationary only after first differencing), we test for long-run relationships using the **Johansen Cointegration Test**. The presence of cointegration suggests that a Vector Error Correction Model (VECM) or VAR in levels/differences can be used to capture both short-term dynamics and long-term equilibrium.

### Model 1: Benchmark VAR

The traditional approach models CPI based primarily on the two most volatile sub-indices: Food and Fuel.
A Vector Autoregression (VAR) is estimated on the **first differences** of three endogenous variables. The lag order $p$ is selected automatically by minimising the **Akaike Information Criterion (AIC)** on the training set (2015–2023).

**Endogenous variables:**

| Variable | Description |
|---|---|
| `Headline_CPI` | All-India Combined CPI General Index |
| `Food_and_Beverages` | CPI sub-index A.1 |
| `Fuel_and_Light` | CPI sub-index A.5 |

**Formula:**
$$ Y_t = c + A_1 Y_{t-1} + A_2 Y_{t-2} + \dots + A_p Y_{t-p} + u_t $$
Where $Y_t$ is a $3 \times 1$ vector of first-differenced endogenous variables:
$$ Y_t = \begin{bmatrix} \Delta \text{CPI}_t \\ \Delta \text{Food\_and\_Beverages}_t \\ \Delta \text{Fuel\_and\_Light}_t \end{bmatrix} $$
$c$ is a vector of constants, $A_i$ are $3 \times 3$ coefficient matrices, and $u_t \sim \text{WN}(0, \Sigma)$ is a vector white-noise error term.

### Model 2: Proposed VAR (Services, Housing & Macro Controls)

Modern inflation is increasingly driven by sticky components (Housing, Services) and external shocks. The VAR framework is expanded to an **8-variable system** that adds:

| Variable | Description |
|---|---|
| `Miscellaneous` | CPI sub-index A.6 — proxy for services inflation |
| `Housing` | CPI sub-index A.4 |
| `Log_USD_INR` | Log of daily INR/USD rate (source: **DEXINUS.xlsx**, FRED) |
| `Repo_Rate` | RBI Repo Rate (% p.a.) |
| `Log_Reserve_Money` | Log of RBI Reserve Money (₹ crore) |
| `Log_Trade_Balance` | $\log(\text{Exports}) - \log(\text{Imports})$ in USD |
| `Log_Forex_Reserves` | Log of Total Foreign Exchange Reserves (USD million) |

Lag order $p$ is again chosen by **AIC** on the training set.

**Formula:**
$$ Z_t = \mu + B_1 Z_{t-1} + B_2 Z_{t-2} + \dots + B_p Z_{t-p} + \varepsilon_t $$
Where $Z_t$ is an $8 \times 1$ vector of first-differenced endogenous variables:
$$ Z_t = \begin{bmatrix} \Delta \text{CPI}_t \\ \Delta \text{Miscellaneous}_t \\ \Delta \text{Housing}_t \\ \Delta \log(\text{USD/INR})_t \\ \Delta \text{Repo\_Rate}_t \\ \Delta \log(\text{Reserve\_Money})_t \\ \Delta \log(\text{Trade\_Balance})_t \\ \Delta \log(\text{Forex\_Reserves})_t \end{bmatrix} $$

$\mu$ is a vector of constants, $B_i$ are $8 \times 8$ coefficient matrices, and $\varepsilon_t \sim \text{WN}(0, \Omega)$.

> **Note:** The Model 2 VAR forecasts for the macro controls also serve as the source of future exogenous values for **Model 4** (ARDL with Controls), ensuring full pipeline consistency.

*Note: Since several variables exhibit cointegration based on the Johansen test, a VAR on first-differenced data provides robust short-term forecasting, though a structural VECM could explicitly capture long-run adjustment dynamics.*

### Model 3: Autoregressive Distributed Lag — ARDL(1, 1, 1)

To quantify the specific distributed-lag impacts of food and fuel price shocks on Headline CPI, we employ an **Autoregressive Distributed Lag (ARDL)** model. Unlike the full VAR system (Models 1 & 2), ARDL focuses on a single equation for `Δ Headline CPI`, conditioning on its own past values and the current and lagged changes in the two key drivers from Model 1: `Food_and_Beverages` and `Fuel_and_Light`.

#### Lag-Order Selection

Three candidate specifications were evaluated on the **training set (2015–2023)** using **AIC** (primary criterion) and **BIC** (secondary), with out-of-sample RMSE and MAE computed on the **test set (2024–2025)**:

| Specification  | AIC      | BIC      | RMSE   | MAE    |
|----------------|----------|----------|--------|--------|
| ARDL(1, 1, 1)  | **−53.32** | **−34.68** | **0.3647** | **0.2738** |
| ARDL(2, 2, 2)  | −50.71   | −24.17   | 0.4078 | 0.3071 |
| ARDL(3, 3, 3)  | −48.59   | −14.21   | 0.4758 | 0.3668 |

**Winner: ARDL(1, 1, 1)** — It achieves the most negative (i.e., best) AIC and BIC across all three candidates, and also delivers the lowest RMSE and MAE on the held-out test set. Adding more lags overfits the short training sample without improving predictive accuracy.

#### Model Specification

The selected model, **ARDL(1, 1, 1)**, is defined on first-differenced data as:

$$
\Delta \text{CPI}_t = c
  + \phi_1\, \Delta \text{CPI}_{t-1}
  + \beta_{10}\, \Delta \text{Food}_t + \beta_{11}\, \Delta \text{Food}_{t-1}
  + \gamma_{10}\, \Delta \text{Fuel}_t + \gamma_{11}\, \Delta \text{Fuel}_{t-1}
  + \epsilon_t
$$

Where:
- $p = 1$: one autoregressive lag of the dependent variable $\Delta\text{CPI}$
- $q_1 = 1$: one distributed lag for $\Delta\text{Food\_and\_Beverages}$ (current + one lag)
- $q_2 = 1$: one distributed lag for $\Delta\text{Fuel\_and\_Light}$ (current + one lag)
- $c$ is a constant term; $\epsilon_t \sim \text{WN}(0, \sigma^2)$

---

### Model 4: ARDL with Macro Controls — ARDL4(1, 1, 1ctrl)

Model 4 extends Model 3 by adding **five macro control variables** as additional exogenous regressors, capturing the external policy and financial environment that Model 3 ignores. The controls are borrowed from the Model 2 VAR: `Log_USD_INR`, `Repo_Rate`, `Log_Reserve_Money`, `Log_Trade_Balance`, and `Log_Forex_Reserves`.

This allows the ARDL framework to attribute short-run CPI dynamics to both the direct supply-side shocks (food and fuel) and the broader monetary and external sector conditions simultaneously.

#### Lag-Order Selection

Three candidate specifications were evaluated on the **training set (2015–2023)** using **AIC** (primary) and **BIC** (secondary). Food/fuel lags are varied across candidates; control variable lags are kept at 1 to limit parameter proliferation:

| Specification            | AIC      | BIC    | RMSE   | MAE    |
|--------------------------|----------|--------|--------|--------|
| **ARDL4(1, food/fuel=1, ctrl=1)** | **−44.51** | 0.77 | **0.6064** | **0.4471** |
| ARDL4(1, food/fuel=2, ctrl=1) | −43.78 | 6.82 | 0.6580 | 0.5056 |
| ARDL4(2, food/fuel=2, ctrl=1) | −41.94 | 11.14 | 0.6403 | 0.4847 |

**Winner: ARDL4(1, 1, 1ctrl)** — Achieves the lowest AIC. Note that Model 4 has higher RMSE than Model 3 on the test set because adding 5 extra parameters with only 1 lag each increases the in-sample fit penalty while reducing parsimony. The model is theoretically richer, capturing monetary and external sector channels.

#### Model Specification

The selected model, **ARDL4(1, 1, 1ctrl)**, is defined on first-differenced data as:

$$
\Delta \text{CPI}_t = c
  + \phi_1\, \Delta \text{CPI}_{t-1}
  + \beta_{10}\, \Delta \text{Food}_t + \beta_{11}\, \Delta \text{Food}_{t-1}
  + \gamma_{10}\, \Delta \text{Fuel}_t + \gamma_{11}\, \Delta \text{Fuel}_{t-1}
  + \delta_1\, \Delta \log(\text{USD/INR})_t + \delta_2\, \Delta \log(\text{USD/INR})_{t-1}
  + \lambda_1\, \Delta \text{RepoRate}_t + \lambda_2\, \Delta \text{RepoRate}_{t-1}
  + \mu_1\, \Delta \log(\text{ReserveM})_t + \mu_2\, \Delta \log(\text{ReserveM})_{t-1}
  + \nu_1\, \Delta \log(\text{TradeBal})_t + \nu_2\, \Delta \log(\text{TradeBal})_{t-1}
  + \rho_1\, \Delta \log(\text{Forex})_t + \rho_2\, \Delta \log(\text{Forex})_{t-1}
  + \epsilon_t
$$

Where:
- $p = 1$: one AR lag for $\Delta\text{CPI}$
- $q_{\text{food}} = q_{\text{fuel}} = 1$: one distributed lag for food and fuel shocks
- $q_{\text{ctrl}} = 1$: one distributed lag for each of the five macro controls
- $c$ is a constant term; $\epsilon_t \sim \text{WN}(0, \sigma^2)$

**For out-of-sample forecasting**, the future values of the macro controls are sourced from the Model 2 VAR projections, ensuring full consistency across the pipeline.