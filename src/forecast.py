import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model
import warnings
warnings.filterwarnings('ignore')

def run_forecast(df, results_dir="results", steps=120): # 120 months = 10 years
    os.makedirs(results_dir, exist_ok=True)
    
    # Use full data for differencing
    full_diff = df.diff().dropna()
    last_cpi = df['Headline_CPI'].iloc[-1]
    
    # Future dates
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=steps, freq='MS')
    
    # --- MODEL 1 Forecast ---
    m1_vars = ['Headline_CPI', 'Food_and_Beverages', 'Fuel_and_Light']
    model1 = VAR(full_diff[m1_vars])
    res1 = model1.fit(ic='aic')
    fc1_diff = res1.forecast(full_diff[m1_vars].values[-res1.k_ar:], steps=steps)
    fc1_cpi = last_cpi + np.cumsum(fc1_diff[:, 0])
    
    # Extract Confidence Intervals for VAR
    fc1_int = res1.forecast_interval(full_diff[m1_vars].values[-res1.k_ar:], steps=steps, alpha=0.05)
    lower_diff1, upper_diff1 = fc1_int[1][:, 0], fc1_int[2][:, 0]
    fc1_lower = last_cpi + np.cumsum(lower_diff1)
    fc1_upper = last_cpi + np.cumsum(upper_diff1)
    
    # --- MODEL 2 Forecast ---
    m2_vars = ['Headline_CPI', 'Miscellaneous', 'Housing', 'Log_USD_INR', 'Repo_Rate', 'Log_Reserve_Money', 'Log_Trade_Balance', 'Log_Forex_Reserves']
    model2 = VAR(full_diff[m2_vars])
    res2 = model2.fit(ic='aic')
    fc2_diff = res2.forecast(full_diff[m2_vars].values[-res2.k_ar:], steps=steps)
    fc2_cpi = last_cpi + np.cumsum(fc2_diff[:, 0])
    
    fc2_int = res2.forecast_interval(full_diff[m2_vars].values[-res2.k_ar:], steps=steps, alpha=0.05)
    lower_diff2, upper_diff2 = fc2_int[1][:, 0], fc2_int[2][:, 0]
    fc2_lower = last_cpi + np.cumsum(lower_diff2)
    fc2_upper = last_cpi + np.cumsum(upper_diff2)
    
    # --- MODEL 3 Forecast ---
    garch = arch_model(full_diff['Log_USD_INR'] * 100, vol='Garch', p=1, q=1)
    res_garch = garch.fit(disp='off')
    vol_full = res_garch.conditional_volatility / 100
    
    forecasts = res_garch.forecast(horizon=steps)
    vol_future = np.sqrt(forecasts.variance.values[-1, :]) / 100
    
    model3 = ARIMA(full_diff['Headline_CPI'], exog=vol_full, order=(1, 0, 1))
    res3 = model3.fit()
    
    # Get Forecast and CI
    fc3_res = res3.get_forecast(steps=steps, exog=vol_future)
    fc3_diff = fc3_res.predicted_mean
    fc3_conf = fc3_res.conf_int(alpha=0.05)
    fc3_cpi = last_cpi + np.cumsum(fc3_diff.values)
    fc3_lower = last_cpi + np.cumsum(fc3_conf.iloc[:, 0].values)
    fc3_upper = last_cpi + np.cumsum(fc3_conf.iloc[:, 1].values)
    
    # Clamp confidence bands to the realistic CPI range so they don't blow up the y-axis
    Y_MIN, Y_MAX = 100, 300
    fc1_lower = np.clip(fc1_lower, Y_MIN, Y_MAX)
    fc1_upper = np.clip(fc1_upper, Y_MIN, Y_MAX)
    fc2_lower = np.clip(fc2_lower, Y_MIN, Y_MAX)
    fc2_upper = np.clip(fc2_upper, Y_MIN, Y_MAX)
    fc3_lower = np.clip(fc3_lower, Y_MIN, Y_MAX)
    fc3_upper = np.clip(fc3_upper, Y_MIN, Y_MAX)
    
    # --- PLOT FORECASTS ---
    plt.figure(figsize=(14, 7))
    plt.plot(df.index[-60:], df['Headline_CPI'].iloc[-60:], label="Historical CPI", color='black', linewidth=2)
    
    # Model 1
    plt.plot(future_dates, fc1_cpi, label="Model 1 (Benchmark VAR)", linestyle='--', color='blue')
    plt.fill_between(future_dates, fc1_lower, fc1_upper, color='blue', alpha=0.1)
    
    # Model 2
    plt.plot(future_dates, fc2_cpi, label="Model 2 (Proposed VAR with Controls)", linestyle='-.', color='green')
    plt.fill_between(future_dates, fc2_lower, fc2_upper, color='green', alpha=0.1)
    
    # Model 3
    plt.plot(future_dates, fc3_cpi, label="Model 3 (GARCH-X ARMAX)", linestyle=':', color='red', linewidth=2)
    plt.fill_between(future_dates, fc3_lower, fc3_upper, color='red', alpha=0.1)
    
    plt.title("Indian Headline CPI Forecast (2026-2035) using 3 Econometric Models")
    plt.ylabel("Headline CPI Index")
    plt.ylim(Y_MIN, Y_MAX)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "cpi_forecasts.png"), dpi=300)
    plt.close()
    
    print("Saved forecasts to results/cpi_forecasts.png")

if __name__ == "__main__":
    df = pd.read_csv("c:/Users/tarun/BITS/3-2/AE/project3/CPI-forecasting/data/processed_data.csv", index_col=0, parse_dates=True)
    run_forecast(df, "c:/Users/tarun/BITS/3-2/AE/project3/CPI-forecasting/results")
