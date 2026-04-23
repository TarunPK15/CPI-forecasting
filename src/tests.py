import pandas as pd
import numpy as np
import os
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen
import warnings
warnings.filterwarnings('ignore')

def run_tests(df, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    report_lines = []
    
    report_lines.append("=== AUGMENTED DICKEY-FULLER (ADF) TEST ===")
    report_lines.append("Null Hypothesis: The series has a unit root (is non-stationary)\n")
    
    # Run ADF on levels and first differences
    stationary_vars = []
    non_stationary_vars = []
    
    for col in df.columns:
        result = adfuller(df[col].dropna())
        pval = result[1]
        report_lines.append(f"{col}:")
        report_lines.append(f"  ADF Statistic: {result[0]:.4f}")
        report_lines.append(f"  p-value: {pval:.4f}")
        
        if pval < 0.05:
            report_lines.append("  Result: Stationary (Reject Null)")
            stationary_vars.append(col)
        else:
            report_lines.append("  Result: Non-Stationary (Fail to Reject Null)")
            non_stationary_vars.append(col)
            # Check first diff
            diff_result = adfuller(df[col].diff().dropna())
            diff_pval = diff_result[1]
            if diff_pval < 0.05:
                report_lines.append(f"  1st Diff Result: Stationary (p-value: {diff_pval:.4f}) -> I(1)")
            else:
                report_lines.append(f"  1st Diff Result: Non-Stationary (p-value: {diff_pval:.4f}) -> I(>1)")
        report_lines.append("")
        
    report_lines.append("\n=== JOHANSEN COINTEGRATION TEST ===")
    report_lines.append("Testing cointegration among Model 2 variables: Headline_CPI, Miscellaneous, Housing, Log_USD_INR")
    
    model2_vars = ['Headline_CPI', 'Miscellaneous', 'Housing', 'Log_USD_INR']
    df_johansen = df[model2_vars].dropna()
    
    # Run Johansen Test
    # det_order=-1 for no constant, 0 for constant, 1 for constant+trend
    # k_ar_diff=1 means 1 lag in VAR
    johansen_res = coint_johansen(df_johansen, det_order=0, k_ar_diff=1)
    
    report_lines.append("\nTrace Statistics:")
    for i, trace_stat in enumerate(johansen_res.lr1):
        crit_val = johansen_res.cvt[i, 1]  # 5% critical value
        report_lines.append(f"r <= {i}: Trace Stat = {trace_stat:.4f}, 5% Critical Value = {crit_val:.4f}")
        if trace_stat > crit_val:
            report_lines.append(f"  -> Reject null of r <= {i}. There is cointegration.")
        else:
            report_lines.append(f"  -> Fail to reject null of r <= {i}. No further cointegration.")
            
    with open(os.path.join(results_dir, "stationarity_cointegration_report.txt"), "w") as f:
        f.write("\n".join(report_lines))
        
    print("Saved test reports to results/stationarity_cointegration_report.txt")

if __name__ == "__main__":
    df = pd.read_csv("c:/Users/tarun/BITS/3-2/AE/project3/CPI-forecasting/data/processed_data.csv", index_col=0, parse_dates=True)
    run_tests(df, "c:/Users/tarun/BITS/3-2/AE/project3/CPI-forecasting/results")
