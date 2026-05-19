import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats.mstats import winsorize
from scipy.stats import norm

# --- 1. Load Data & Final Preparation ---
print("--- Starting Final, Comprehensive Analysis for H5 ---")
file_path = r"C:\Users\hendr\Desktop\H5_final_dyad_panel_comprehensive.csv"
df = pd.read_csv(file_path)

# Create dyad-level university collaboration variables
df['University_Collab_Tie'] = df[['University_Collab_Dummy_i', 'University_Collab_Dummy_j']].max(axis=1)
df['University_Coop_Length_Max'] = df[['University_Coop_Length_i', 'University_Coop_Length_j']].max(axis=1)

# Define variables for the nested models
dep_prob = 'CP_Collab'
dep_count = 'CP_Count'
dep_quality = 'Avg_Patent_Quality'
dep_novelty = 'Avg_Patent_Novelty'

# Sets of independent variables for our models
firm_controls = ['Size_i', 'Age (years)_i', 'RnD Intensity_i']
prox_vars = ['GeogDist', 'StratDist', 'TechDist', 'SizeDiff']
formal_ties = ['is_customer', 'is_supplier', 'is_partner', 'University_Collab_Tie', 'University_Coop_Length_Max']
informal_ties = ['Direct_Trust_Tie'] # FIXED: Using your actual variable!

# Data cleaning
all_vars = list(set([dep_prob, dep_count, dep_quality, dep_novelty] + prox_vars + formal_ties + informal_ties + firm_controls))
df_model = df.dropna(subset=all_vars).copy()
print(f"Loaded and cleaned data. N = {len(df_model)}")

# Winsorize continuous variables to handle outliers
continuous_vars = ['GeogDist', 'StratDist', 'TechDist', 'SizeDiff', 'Size_i', 'Age (years)_i', 'RnD Intensity_i', 'University_Coop_Length_Max']
for var in continuous_vars:
    df_model[var] = winsorize(df_model[var], limits=[0.01, 0.01])

# --- LOGIT SPECS ---
model_specs = {
    'Model 1.1: Base + Proximity': prox_vars + firm_controls,
    'Model 1.2: + Formal Ties': prox_vars + formal_ties + firm_controls,
    'Model 1.3: + Informal Ties (Direct Trust)': prox_vars + formal_ties + informal_ties + firm_controls
}

# --- 2. Run Regression Models ---

# Part 1: Logistic Regression on Probability of Collaboration
print("\n\n--- Part 1: Probability of Collaboration (Dependent Var: CP_Collab) ---")
Y_prob = df_model[dep_prob]
last_logit_model = None

for name, var_list in model_specs.items():
    print(f"\n--- {name} ---")
    X = sm.add_constant(df_model[var_list])
    model = sm.Logit(Y_prob, X).fit(disp=0)
    print(model.summary())
    last_logit_model = model

# --- HECKMAN CORRECTION STEP: Calculate the Inverse Mills Ratio (IMR) ---
df_model['linear_predictor'] = last_logit_model.fittedvalues
df_model['IMR'] = norm.pdf(df_model['linear_predictor']) / norm.cdf(df_model['linear_predictor'])
print("\n--- Inverse Mills Ratio (IMR) calculated using 'Age' as the exclusion restriction for subsequent models ---")


# --- Setup OLS Specs (Excluding Age, Including IMR) ---
ols_firm_controls = ['Size_i', 'RnD Intensity_i', 'IMR'] 
ols_model_specs = {
    'Model X.1: Base + Proximity': prox_vars + ols_firm_controls,
    'Model X.2: + Formal Ties': prox_vars + formal_ties + ols_firm_controls,
    'Model X.3: + Informal Ties (Direct Trust)': prox_vars + formal_ties + informal_ties + ols_firm_controls
}

# Part 2: OLS Regression on Intensity of Collaboration (Volume)
print("\n\n--- Part 2: Intensity of Collaboration (Dependent Var: log(CP_Count)) ---")
df_pos_counts = df_model[df_model[dep_count] > 0].copy()
df_pos_counts['log_CP_Count'] = np.log(df_pos_counts[dep_count])
Y_count = df_pos_counts['log_CP_Count']

for name, var_list in ols_model_specs.items():
    print(f"\n--- {name.replace('X.', '2.')} ---")
    X = sm.add_constant(df_pos_counts[var_list])
    model = sm.OLS(Y_count, X).fit()
    print(model.summary())


# --- Analysis for Collaboration Quality ---
print("\n\n--- Part 3: Collaboration Quality (Dependent Var: Avg_Patent_Quality) ---")
df_pos_quality = df_model[df_model[dep_count] > 0].copy()
Y_quality = df_pos_quality[dep_quality]

for name, var_list in ols_model_specs.items():
    print(f"\n--- {name.replace('X.', '3.')} ---")
    X = sm.add_constant(df_pos_quality[var_list])
    model = sm.OLS(Y_quality, X).fit()
    print(model.summary())


# --- Analysis for Collaboration Novelty ---
print("\n\n--- Part 4: Collaboration Novelty (Dependent Var: Avg_Patent_Novelty) ---")
df_pos_novelty = df_model[df_model[dep_count] > 0].copy()
Y_novelty = df_pos_novelty[dep_novelty]

for name, var_list in ols_model_specs.items():
    print(f"\n--- {name.replace('X.', '4.')} ---")
    X = sm.add_constant(df_pos_novelty[var_list])
    model = sm.OLS(Y_novelty, X).fit()
    print(model.summary())

print("\n--- H5 Analysis Complete ---")