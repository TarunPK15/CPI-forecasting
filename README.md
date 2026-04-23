# Forecasting Indian Headline CPI: Services, Housing, and Commodity Shocks vs. Traditional Models

This project develops an applied econometric pipeline to forecast the Indian Headline Consumer Price Index (CPI). It evaluates traditional benchmark models against proposed models that incorporate services, housing, and external macroeconomic shocks (proxied by the USD/INR exchange rate, repo rate, money supply, trade balance, and forex reserves).

## Project Structure
- `data/raw/`: Directory containing raw `.csv` and `.xlsx` datasets from the RBI DBIE and other sources.
- `data/processed_data.csv`: The combined, aligned, and interpolated monthly panel data from Jan 2015 to Dec 2025.
- `src/`: Contains all the Python modules for the MVP pipeline.
  - `data_prep.py`: Cleans and merges multiple Excel/CSV files into a unified monthly dataset.
  - `eda.py`: Performs Exploratory Data Analysis, generating line plots and ACF/PACF charts.
  - `tests.py`: Conducts Augmented Dickey-Fuller (ADF) tests for unit roots and Johansen tests for cointegration.
  - `models.py`: Fits and evaluates the three core econometric models on a Train/Test split.
  - `forecast.py`: Uses the full dataset to generate out-of-sample forecasts up to 2035 with 95% confidence intervals.
- `results/`: Directory containing generated plots, summaries, and textual reports (stationarity, cointegration, model evaluation).
- `main.py`: The master execution script that runs the entire pipeline end-to-end.

## Dependencies
- `pandas` (Data manipulation)
- `numpy` (Numerical computing)
- `statsmodels` (Econometric modeling, VAR, VECM, ADF, ARMAX)
- `arch` (Volatility modeling, GARCH-X)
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

4. **Model Evaluation**: Train the VAR and GARCH-X models on a split dataset and calculate RMSE/MAE.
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
The traditional approach models CPI based primarily on volatile components like Food and Fuel.
We estimate a Vector Autoregression (VAR) on the first differences of `Headline CPI`, `Food_and_Beverages`, and `Fuel_and_Light`. VAR captures the linear interdependencies among these endogenous variables.

**Formula:**
$$ Y_t = c + A_1 Y_{t-1} + A_2 Y_{t-2} + \dots + A_p Y_{t-p} + u_t $$
Where $Y_t$ is a $3 \times 1$ vector of endogenous variables at time $t$:
$$ Y_t = \begin{bmatrix} \Delta \text{CPI}_t \\ \Delta \text{Food\_and\_Beverages}_t \\ \Delta \text{Fuel\_and\_Light}_t \end{bmatrix} $$
$c$ is a vector of constants, $A_i$ are $3 \times 3$ coefficient matrices, and $u_t$ is a vector of error terms.
### Model 2: Proposed VAR (Miscellaneous, Housing, & Macro Controls)
Modern inflation is increasingly driven by sticky components (Housing, Services) and external shocks. We expand the VAR framework to include:
- `Miscellaneous` (often used as a proxy for Services in Indian CPI)
- `Housing`
- `Log_USD_INR`
- `Macro Controls` (Repo Rate, Log Reserve Money, Log Trade Balance, Log Forex Reserves)

**Formula:**
$$ Z_t = \mu + B_1 Z_{t-1} + B_2 Z_{t-2} + \dots + B_p Z_{t-p} + \varepsilon_t $$
Where $Z_t$ is an $8 \times 1$ vector of differenced endogenous variables:
$$ Z_t = \begin{bmatrix} \Delta \text{CPI}_t \\ \Delta \text{Miscellaneous}_t \\ \Delta \text{Housing}_t \\ \Delta \log(\text{USD/INR})_t \\ \Delta \text{Repo\_Rate}_t \\ \Delta \log(\text{Reserve\_Money})_t \\ \Delta \log(\text{Trade\_Balance})_t \\ \Delta \log(\text{Forex\_Reserves})_t \end{bmatrix} $$

*Note: Since the variables exhibit cointegration based on the Johansen test, estimating a VAR on differenced data provides robust short-term forecasting, though a structural VECM could explicitly model the long-run adjustment.*

### Model 3: Volatility Augmented (GARCH-X)
Exchange rate shocks (USD/INR) exhibit volatility clustering. We use a **Generalized Autoregressive Conditional Heteroskedasticity (GARCH(1,1))** model to estimate the time-varying volatility of the USD/INR returns. We then include this estimated conditional volatility as an exogenous shock (the 'X') in an **ARMAX** model for Headline CPI. This captures how uncertainty in external markets translates into domestic inflation.

**Formulas:**
1. **USD/INR Volatility Model (GARCH(1,1))**:
   Let $r_t = \Delta \log(\text{USD/INR})_t$. The conditional variance $\sigma_t^2$ is modeled as:
   $$ r_t = \mu_r + a_t, \quad a_t = \sigma_t z_t $$
   $$ \sigma_t^2 = \omega + \alpha a_{t-1}^2 + \beta \sigma_{t-1}^2 $$
   Where $z_t \sim N(0,1)$, $\alpha$ is the ARCH term (impact of recent shocks), and $\beta$ is the GARCH term (persistence of volatility).

2. **CPI Mean Equation (ARMAX(1,1))**:
   The extracted conditional volatility $\hat{\sigma}_t$ is injected as an exogenous covariate:
   $$ \Delta \text{CPI}_t = c + \phi_1 \Delta \text{CPI}_{t-1} + \gamma \hat{\sigma}_{t} + \theta_1 \epsilon_{t-1} + \epsilon_t $$
   Where $\gamma$ captures the direct impact of exchange rate volatility on domestic headline inflation.
