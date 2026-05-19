import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

# --- 0. Configuration & File Paths ---
base_path = r"C:\Users\hendr\Desktop\ZLDATA DATASETS"
path_company_change = f"{base_path}\\15 THIS ONE 上市公司高管个人特征数据库1990-2022年\\company_change_industry_score.csv"
path_exec_roles_1 = f"{base_path}\\15 THIS ONE 上市公司高管个人特征数据库1990-2022年\\1990-2022上市公司高管数据_yearly_part_1_with_history.csv"
path_exec_roles_2 = f"{base_path}\\15 THIS ONE 上市公司高管个人特征数据库1990-2022年\\1990-2022上市公司高管数据_yearly_part_2_with_history.csv"
path_exec_roles_3 = f"{base_path}\\15 THIS ONE 上市公司高管个人特征数据库1990-2022年\\1990-2022上市公司高管数据_yearly_part_3_with_history.csv"
path_inventor_panel = f"{base_path}\\07 THIS ONE 全国专利及引用被引用数据1985-2024年\\inventor_yearly_panel.csv"

# --- Analysis Parameters ---
START_YEAR = 2003
END_YEAR = 2021
# Define which roles are considered 'strategic'
STRATEGIC_EXEC_ROLES = ['Executive Board / C-Suite', 'Board of Directors']
OUTPUT_FILE = f"{base_path}\\H3_final_firm_year_panel_advanced.csv"

print("--- Starting Advanced Analysis for H3 with Executive Roles ---")

# --- Step 1: Load Base Data and Calculate Tech Reorientation ---
print("\nStep 1: Loading base firm-year data and calculating Tech Reorientation...")
df_firm = pd.read_csv(path_company_change)
df_firm.sort_values(['Stock ID', 'Year'], inplace=True)
df_firm['KB_X_lagged'] = df_firm.groupby('Stock ID')['Knowledge Base (X)'].shift(1)
df_firm['KB_Y_lagged'] = df_firm.groupby('Stock ID')['Knowledge Base (Y)'].shift(1)
df_firm['TechReorientation'] = np.sqrt(
    (df_firm['Knowledge Base (X)'] - df_firm['KB_X_lagged'])**2 +
    (df_firm['Knowledge Base (Y)'] - df_firm['KB_Y_lagged'])**2
)
df_firm.drop(columns=['KB_X_lagged', 'KB_Y_lagged'], inplace=True)
df_firm.rename(columns={
    'Industry_Code_Shift_Distance': 'IndustryCodeChange',
    'Business_Desc_Change_Score': 'BusinessDescChange'
}, inplace=True)

# --- Step 2: Process Role-Specific Executive Mobility ---
print("\nStep 2: Processing role-specific executive mobility...")
df_exec1 = pd.read_csv(path_exec_roles_1, low_memory=False)
df_exec2 = pd.read_csv(path_exec_roles_2, low_memory=False)
df_exec3 = pd.read_csv(path_exec_roles_3, low_memory=False)
df_exec = pd.concat([df_exec1, df_exec2, df_exec3], ignore_index=True)
df_exec.rename(columns={'股票代码': 'Stock ID'}, inplace=True)
df_exec.dropna(subset=['Year', 'Person_ID', 'Stock ID', 'Position'], inplace=True)

# Identify "new" executives for each firm-year
df_exec['exec_firm_year'] = df_exec['Person_ID'] + "_" + df_exec['Stock ID'].astype(str) + "_" + df_exec['Year'].astype(str)
df_exec['exec_firm_prev_year'] = df_exec['Person_ID'] + "_" + df_exec['Stock ID'].astype(str) + "_" + (df_exec['Year'] - 1).astype(str)
all_exec_firm_years = set(df_exec['exec_firm_year'])
df_exec['Is_New_Exec'] = ~df_exec['exec_firm_prev_year'].isin(all_exec_firm_years)
df_new_execs = df_exec[df_exec['Is_New_Exec']].copy()

# Create flags for strategic vs. governance roles
df_new_execs['Is_Strategic_Role'] = df_new_execs['Position'].isin(STRATEGIC_EXEC_ROLES)

# Aggregate counts for each type of new executive hire
exec_strategic_mobility = df_new_execs[df_new_execs['Is_Strategic_Role']].groupby(['Year', 'Stock ID']).agg(NewStrategicExecs_Count=('Person_ID', 'nunique')).reset_index()
exec_governance_mobility = df_new_execs[~df_new_execs['Is_Strategic_Role']].groupby(['Year', 'Stock ID']).agg(NewGovernanceExecs_Count=('Person_ID', 'nunique')).reset_index()


# --- Step 3: Process Inventor Mobility ---
print("\nStep 3: Processing inventor mobility...")
df_inv = pd.read_csv(path_inventor_panel, low_memory=False)
df_inv.rename(columns={'Current Company': 'Stock ID'}, inplace=True)
df_inv.dropna(subset=['Year', 'Person-ID', 'Stock ID'], inplace=True)
df_inv['Stock ID'] = df_inv['Stock ID'].astype(str).str.split('.').str[0]
df_inv['inventor_firm_year'] = df_inv['Person-ID'] + "_" + df_inv['Stock ID'].astype(str) + "_" + df_inv['Year'].astype(str)
df_inv['inventor_firm_prev_year'] = df_inv['Person-ID'] + "_" + df_inv['Stock ID'].astype(str) + "_" + (df_inv['Year'] - 1).astype(str)
all_inventor_firm_years = set(df_inv['inventor_firm_year'])
df_inv['Is_New_Inventor'] = ~df_inv['inventor_firm_prev_year'].isin(all_inventor_firm_years)
inventor_mobility = df_inv[df_inv['Is_New_Inventor']].groupby(['Year', 'Stock ID']).agg(NewInventors_Count=('Person-ID', 'nunique')).reset_index()


# --- Step 4: Merge and Create Differentiated Cumulative Lags ---
print("\nStep 4: Merging data and creating differentiated cumulative lags...")
df_firm['Stock ID'] = df_firm['Stock ID'].astype(str)
exec_strategic_mobility['Stock ID'] = exec_strategic_mobility['Stock ID'].astype(str)
exec_governance_mobility['Stock ID'] = exec_governance_mobility['Stock ID'].astype(str)
inventor_mobility['Stock ID'] = inventor_mobility['Stock ID'].astype(str)

df_merged = pd.merge(df_firm, exec_strategic_mobility, on=['Year', 'Stock ID'], how='left')
df_merged = pd.merge(df_merged, exec_governance_mobility, on=['Year', 'Stock ID'], how='left')
df_merged = pd.merge(df_merged, inventor_mobility, on=['Year', 'Stock ID'], how='left')
df_merged[['NewStrategicExecs_Count', 'NewGovernanceExecs_Count', 'NewInventors_Count']] = df_merged[['NewStrategicExecs_Count', 'NewGovernanceExecs_Count', 'NewInventors_Count']].fillna(0)

df_merged.sort_values(['Stock ID', 'Year'], inplace=True)
# 5-year window for executives
df_merged['NewStrategicExecs_cum_5yr'] = df_merged.groupby('Stock ID')['NewStrategicExecs_Count'].rolling(window=5, min_periods=1).sum().reset_index(level=0, drop=True).shift(1)
df_merged['NewGovernanceExecs_cum_5yr'] = df_merged.groupby('Stock ID')['NewGovernanceExecs_Count'].rolling(window=5, min_periods=1).sum().reset_index(level=0, drop=True).shift(1)
# 2-year window for inventors
df_merged['NewInventors_cum_2yr'] = df_merged.groupby('Stock ID')['NewInventors_Count'].rolling(window=2, min_periods=1).sum().reset_index(level=0, drop=True).shift(1)


# --- Step 5: Run Final Regressions ---
print("\nStep 5: Running final Two-Way Fixed Effects regressions...")
dep_vars = ['TechReorientation', 'BusinessDescChange', 'IndustryCodeChange']
ind_vars = [
    'NewStrategicExecs_cum_5yr',
    'NewGovernanceExecs_cum_5yr',
    'NewInventors_cum_2yr',
    'Size',
    'Age (years)',
    'RnD Intensity'
]

df_model = df_merged.dropna(subset=dep_vars + ind_vars).copy()
df_model = df_model.set_index(['Stock ID', 'Year'])

for dep_var in dep_vars:
    print(f"\n==============================================================================")
    print(f" Dependent Variable: {dep_var}")
    print(f"==============================================================================")
    
    Y = df_model[dep_var]
    X = df_model[ind_vars]
    X = sm.add_constant(X)
    
    model = PanelOLS(Y, X, entity_effects=True, time_effects=True)
    results = model.fit()
    
    print(results)

print("\n--- Analysis Complete ---")
df_model.to_csv(OUTPUT_FILE)