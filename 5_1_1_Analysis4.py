import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats.mstats import winsorize
from scipy.stats import norm

# --- 1. Load Data & Final Preparation ---
print("--- Starting Statistical Analysis ---")
file_path = r"C:\Users\hendr\Desktop\final_dyad_dataset_sampled.csv"
df = pd.read_csv(file_path)

# Handle potential NaN values in PCA-based columns
df['TechDist'] = df['TechDist'].fillna(0)

# Define our variables
dep_var_prob = 'CP_Collab'
dep_var_count = 'CP_Count'
ind_vars_prox = ['GeogDist', 'StratDist', 'TechDist', 'SizeDiff']

# --- THE EXCLUSION RESTRICTION ---
# Age predicts IF they collaborate, but is excluded from HOW MUCH they collaborate
exclusion_vars = ['Age (years)_i'] 

# Controls used in both stages
control_vars_both = ['Size_i', 'RnD Intensity_i']

# Define final variable lists for each model
ind_vars_logit = ind_vars_prox + control_vars_both + exclusion_vars
ind_vars_ols = ind_vars_prox + control_vars_both  # Age is excluded here!

all_ind_vars = list(set(ind_vars_logit + ind_vars_ols))

# Drop any rows with missing data
df_model = df.dropna(subset=[dep_var_prob, dep_var_count] + all_ind_vars).copy()
print(f"Initial model dataset has {len(df_model)} observations.")

# --- Handle Outliers by Winsorizing ---
df_model['RnD Intensity_i'] = winsorize(df_model['RnD Intensity_i'], limits=[0, 0.01])


# --- 2. Regression Modeling ---

# --- Model 1: Logistic Regression (Probability of Collaboration) ---
print("\n--- Logistic Regression Results (Dependent Var: CP_Collab) ---")
Y_logit = df_model[dep_var_prob]
X_logit = df_model[ind_vars_logit]
X_logit = sm.add_constant(X_logit)

logit_model = sm.Logit(Y_logit, X_logit).fit()
print(logit_model.summary())

# --- HECKMAN CORRECTION STEP: Calculate the Inverse Mills Ratio (IMR) ---
df_model['linear_predictor'] = logit_model.fittedvalues
df_model['IMR'] = norm.pdf(df_model['linear_predictor']) / norm.cdf(df_model['linear_predictor'])
print("\n--- Inverse Mills Ratio (IMR) calculated using 'Age' as the exclusion restriction ---")


# --- Model 2: OLS Regression on Log-Transformed Count (Intensity of Collaboration) ---
print("\n--- OLS Regression on Log-Transformed Positive Counts (Dependent Var: log(CP_Count)) ---")

df_positive_counts = df_model[df_model['CP_Count'] > 0].copy()
df_positive_counts['log_CP_Count'] = np.log(df_positive_counts['CP_Count'])

Y_ols = df_positive_counts['log_CP_Count']

# Define the variables for OLS (Includes IMR, Excludes Age)
X_ols = df_positive_counts[ind_vars_ols + ['IMR']]
X_ols = sm.add_constant(X_ols)

ols_model = sm.OLS(endog=Y_ols, exog=X_ols).fit()
print(ols_model.summary())


# --- 3. Post-Estimation Diagnostics (Checking if the Collinearity trap is fixed) ---
print("\n--- Variance Inflation Factor (VIF) for the Second Stage OLS ---")
vif_data_ols = pd.DataFrame()
vif_data_ols["feature"] = X_ols.columns
vif_data_ols["VIF"] = [variance_inflation_factor(X_ols.values, i) for i in range(X_ols.shape[1])]
print(vif_data_ols.to_string())

print("\n--- Analysis Complete ---")