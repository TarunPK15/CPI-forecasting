import pandas as pd
import numpy as np
import os
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

def evaluate_models(df, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    report_lines = []
    
    # Train-Test Split (Train: 2015-2023, Test: 2024-2025)
    train = df.loc[:'2023-12-01']
    test = df.loc['2024-01-01':]
    
    # We will model on First Differences because they are mostly I(1)
    train_diff = train.diff().dropna()
    test_diff = test.diff().dropna()
    # Align test size (since diff drops first row, if test has 24 rows, test_diff has 23 unless we diff full and then split)
    full_diff = df.diff().dropna()
    train_diff = full_diff.loc[:'2023-12-01']
    test_diff = full_diff.loc['2024-01-01':]
    
    report_lines.append("=== MODEL EVALUATION (Train: 2015-2023, Test: 2024-2025) ===\n")
    
    # --- MODEL 1: Benchmark VAR (Food, Fuel) ---
    m1_vars = ['Headline_CPI', 'Food_and_Beverages', 'Fuel_and_Light']
    model1 = VAR(train_diff[m1_vars])
    res1 = model1.fit(ic='aic')
    # Forecast
    lag_order1 = res1.k_ar
    fc1_diff = res1.forecast(train_diff[m1_vars].values[-lag_order1:], steps=len(test_diff))
    # Undifference to get levels (need last train value)
    last_train_cpi = train['Headline_CPI'].iloc[-1]
    fc1_cpi = last_train_cpi + np.cumsum(fc1_diff[:, 0]) # 0 index is Headline_CPI
    
    rmse1 = np.sqrt(mean_squared_error(test['Headline_CPI'], fc1_cpi))
    mae1 = mean_absolute_error(test['Headline_CPI'], fc1_cpi)
    report_lines.append("Model 1: Benchmark VAR (Headline CPI, Food_and_Beverages, Fuel_and_Light)")
    report_lines.append(f"  RMSE: {rmse1:.4f}")
    report_lines.append(f"  MAE: {mae1:.4f}\n")
    
    # --- MODEL 2: Proposed VAR (Services, Housing, USD_INR + Macro Controls) ---
    m2_vars = ['Headline_CPI', 'Miscellaneous', 'Housing', 'Log_USD_INR', 'Repo_Rate', 'Log_Reserve_Money', 'Log_Trade_Balance', 'Log_Forex_Reserves']
    model2 = VAR(train_diff[m2_vars])
    res2 = model2.fit(ic='aic')
    lag_order2 = res2.k_ar
    fc2_diff = res2.forecast(train_diff[m2_vars].values[-lag_order2:], steps=len(test_diff))
    fc2_cpi = last_train_cpi + np.cumsum(fc2_diff[:, 0])
    
    rmse2 = np.sqrt(mean_squared_error(test['Headline_CPI'], fc2_cpi))
    mae2 = mean_absolute_error(test['Headline_CPI'], fc2_cpi)
    report_lines.append("Model 2: Proposed VAR (Headline CPI, Miscellaneous, Housing, Log_USD_INR, Repo_Rate, Log_Reserve_Money, Log_Trade_Balance, Log_Forex_Reserves)")
    report_lines.append(f"  RMSE: {rmse2:.4f}")
    report_lines.append(f"  MAE: {mae2:.4f}\n")
    
    # --- MODEL 3: GARCH-X (Volatility Augmented) ---
    # 1. Fit GARCH(1,1) on Log_USD_INR returns (differences)
    garch = arch_model(train_diff['Log_USD_INR'] * 100, vol='Garch', p=1, q=1) # scale by 100 for optimizer
    res_garch = garch.fit(disp='off')
    # Get conditional volatility for train
    vol_train = res_garch.conditional_volatility / 100
    
    # Forecast volatility for test
    forecasts = res_garch.forecast(horizon=len(test_diff))
    vol_test_variance = forecasts.variance.values[-1, :]
    vol_test = np.sqrt(vol_test_variance) / 100
    
    # 2. Fit ARMAX on Headline_CPI differences using vol_train as exog
    model3 = ARIMA(train_diff['Headline_CPI'], exog=vol_train, order=(1, 0, 1))
    res3 = model3.fit()
    
    # Forecast ARMAX using forecasted volatility
    fc3_diff = res3.forecast(steps=len(test_diff), exog=vol_test)
    fc3_cpi = last_train_cpi + np.cumsum(fc3_diff.values)
    
    rmse3 = np.sqrt(mean_squared_error(test['Headline_CPI'], fc3_cpi))
    mae3 = mean_absolute_error(test['Headline_CPI'], fc3_cpi)
    report_lines.append("Model 3: GARCH-X (ARMAX for CPI with USD_INR Volatility as exogenous shock)")
    report_lines.append(f"  RMSE: {rmse3:.4f}")
    report_lines.append(f"  MAE: {mae3:.4f}\n")
    
    with open(os.path.join(results_dir, "model_evaluation_report.txt"), "w") as f:
        f.write("\n".join(report_lines))
        
    print("Saved model evaluation reports to results/model_evaluation_report.txt")
    
    # Return metrics for reference
    return {
        'Model1': {'RMSE': rmse1, 'MAE': mae1},
        'Model2': {'RMSE': rmse2, 'MAE': mae2},
        'Model3': {'RMSE': rmse3, 'MAE': mae3}
    }

if __name__ == "__main__":
    df = pd.read_csv("c:/Users/tarun/BITS/3-2/AE/project3/CPI-forecasting/data/processed_data.csv", index_col=0, parse_dates=True)
    evaluate_models(df, "c:/Users/tarun/BITS/3-2/AE/project3/CPI-forecasting/results")
