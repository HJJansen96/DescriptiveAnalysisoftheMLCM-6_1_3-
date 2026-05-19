import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
import sys
from functools import reduce

# --- 0. Configuration ---
print("--- SCRIPT CONFIGURATION (Technical vs. Commercial Exec Models) ---")
base_path = r"C:\Users\hendr\Desktop\ZLDATA DATASETS"
PATH_SUPPLY_CHAIN = f"{base_path}\\04 THIS ONE 上市公司-全球供应链数据（2003-2024年）\\final_network_edges_with_history.csv"
MACRO_EDGE_FILES = [
    r'C:\Users\hendr\Desktop\ZLDATA DATASETS\07 THIS ONE 全国专利及引用被引用数据1985-2024年\final_network_edges_macro_yearly_part_1.csv',
    r'C:\Users\hendr\Desktop\ZLDATA DATASETS\07 THIS ONE 全国专利及引用被引用数据1985-2024年\final_network_edges_macro_yearly_part_2.csv',
    r'C:\Users\hendr\Desktop\ZLDATA DATASETS\07 THIS ONE 全国专利及引用被引用数据1985-2024年\final_network_edges_macro_yearly_part_3.csv'
]
EXEC_HISTORY_FILES = [
    r'C:\Users\hendr\Desktop\ZLDATA DATASETS\15 THIS ONE 上市公司高管个人特征数据库1990-2022年\1990-2022上市公司高管数据_yearly_part_1_with_history.csv',
    r'C:\Users\hendr\Desktop\ZLDATA DATASETS\15 THIS ONE 上市公司高管个人特征数据库1990-2022年\1990-2022上市公司高管数据_yearly_part_2_with_history.csv',
    r'C:\Users\hendr\Desktop\ZLDATA DATASETS\15 THIS ONE 上市公司高管个人特征数据库1990-2022年\1990-2022上市公司高管数据_yearly_part_3_with_history.csv'
]
PATH_INVENTOR_PANEL = r'C:\Users\hendr\Desktop\ZLDATA DATASETS\07 THIS ONE 全国专利及引用被引用数据1985-2024年\inventor_yearly_panel.csv'
CONTROL_VARIABLE_FILE = r'C:\Users\hendr\Desktop\ZLDATA DATASETS\H3_final_firm_year_panel_advanced.csv' 

# Analysis Parameters
# NEW: Define keywords for technical roles
TECHNICAL_EXEC_KEYWORDS = ['Technology', 'Technical', 'Engineer', 'R&D', 'Science', 'Scientific', 'CTO', '研发', '技术']
CUMULATIVE_WINDOW = 3
print("Configuration loaded.\n")

# --- Helper Functions (unchanged) ---
def clean_stock_id(series):
    return pd.to_numeric(series, errors='coerce').astype('Int64').astype(str).str.replace('<NA>', '', regex=False)

def load_and_concat(file_list, **kwargs):
    li = []
    for filename in file_list:
        try:
            df = pd.read_csv(filename, low_memory=False, encoding='utf-8', **kwargs)
            li.append(df)
        except FileNotFoundError: print(f"Warning: File not found at {filename}. Skipping.")
    if not li: return pd.DataFrame()
    return pd.concat(li, axis=0, ignore_index=True)

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

# --- Step 1: Processing Moves and Control Variables ---
print("Step 1: Processing Moves and Control Variables...")
inventor_moves = pd.DataFrame()
try:
    inventor_panel = pd.read_csv(PATH_INVENTOR_PANEL, encoding='utf-8')
    inventor_panel.rename(columns={'Current Company': 'Firm_A', 'Companies during past 6 years': 'Past_Companies'}, inplace=True)
    inventor_panel['Year'] = pd.to_numeric(inventor_panel['Year'], errors='coerce').dropna().astype(int)
    inventor_panel['Firm_A'] = clean_stock_id(inventor_panel['Firm_A'])
    inventor_panel.dropna(subset=['Past_Companies'], inplace=True)
    inventor_panel['Firm_B'] = clean_stock_id(inventor_panel['Past_Companies'].str.split(';').str[0])
    inventor_moves = inventor_panel[inventor_panel['Firm_B'].notna() & (inventor_panel['Firm_B'] != '') & (inventor_panel['Firm_A'] != inventor_panel['Firm_B'])].copy()
    inventor_moves = inventor_moves[['Year', 'Person-ID', 'Firm_A', 'Firm_B']].drop_duplicates()
    print(f" -> Identified {len(inventor_moves)} potential inventor moves.")
except Exception as e: print(f"Could not process inventor moves: {e}")

# MODIFIED: Process Executive Moves with Technical vs. Commercial roles
exec_df = load_and_concat(EXEC_HISTORY_FILES)
technical_exec_moves, commercial_exec_moves = pd.DataFrame(), pd.DataFrame()
if not exec_df.empty:
    print(" -> Differentiating executive roles by Technical vs. Commercial...")
    exec_df.rename(columns={'股票代码': 'Firm_A', 'Person_ID': 'Person-ID', 'Position': 'Position', 'Other Employments (6yr window)': 'Prev_Employment'}, inplace=True)
    exec_df['Firm_A'] = clean_stock_id(exec_df['Firm_A'])
    exec_df['exec_firm_year'] = exec_df['Person-ID'].astype(str) + "_" + exec_df['Firm_A'].astype(str) + "_" + exec_df['Year'].astype(str)
    exec_df['exec_firm_prev_year'] = exec_df['Person-ID'].astype(str) + "_" + exec_df['Firm_A'].astype(str) + "_" + (exec_df['Year'] - 1).astype(str)
    all_exec_firm_years = set(exec_df['exec_firm_year'])
    exec_df['Is_New_Exec'] = ~exec_df['exec_firm_prev_year'].isin(all_exec_firm_years)
    new_execs_df = exec_df[exec_df['Is_New_Exec']].copy()
    
    name_to_id_map = exec_df.dropna(subset=['公司名称', 'Firm_A']).drop_duplicates(subset=['公司名称'])
    name_to_id_map = pd.Series(clean_stock_id(name_to_id_map['Firm_A']).values, index=name_to_id_map['公司名称']).to_dict()
    def find_firm_b_id(text, name_map):
        if not isinstance(text, str): return None
        for name, stock_id in name_map.items():
            if name in text: return stock_id
        return None
    new_execs_df['Firm_B'] = new_execs_df['Prev_Employment'].apply(lambda x: find_firm_b_id(x, name_to_id_map))
    new_execs_df = new_execs_df[new_execs_df['Firm_B'].notna() & (new_execs_df['Firm_A'] != new_execs_df['Firm_B'])]
    
    # New categorization logic
    search_pattern = '|'.join(TECHNICAL_EXEC_KEYWORDS)
    new_execs_df['Is_Technical_Role'] = new_execs_df['Position'].str.contains(search_pattern, case=False, na=False)
    
    technical_exec_moves = new_execs_df[new_execs_df['Is_Technical_Role']][['Year', 'Person-ID', 'Firm_A', 'Firm_B']].drop_duplicates()
    commercial_exec_moves = new_execs_df[~new_execs_df['Is_Technical_Role']][['Year', 'Person-ID', 'Firm_A', 'Firm_B']].drop_duplicates()
    print(f" -> Identified {len(technical_exec_moves)} technical and {len(commercial_exec_moves)} commercial executive moves.")

try:
    controls_df = pd.read_csv(CONTROL_VARIABLE_FILE)
    controls_df['Stock ID'] = clean_stock_id(controls_df['Stock ID'])
    print(f" -> Successfully loaded {len(controls_df)} firm-year control observations.")
except Exception as e:
    print(f"CRITICAL: Could not load control variables file. Reason: {e}"); controls_df = pd.DataFrame()

# --- Step 2: Construct Pre-existing Ties Database ---
print("\nStep 2: Constructing Pre-existing Ties Database...")
df_supply = pd.read_csv(PATH_SUPPLY_CHAIN, low_memory=False)
supply_ties_raw = df_supply[['Year', 'Stock-ID (source)', 'Stock-ID (target)']].copy()
supply_ties_raw.columns = ['Year', 'Firm1', 'Firm2']
copatent_df = load_and_concat(MACRO_EDGE_FILES, usecols=['Year', 'Stock-ID (source)', 'Stock-ID (target)'])
copatent_ties_raw = copatent_df.rename(columns={'Stock-ID (source)': 'Firm1', 'Stock-ID (target)': 'Firm2'})
def clean_ties(df_ties):
    df_ties.dropna(inplace=True)
    df_ties['Firm1'] = clean_stock_id(df_ties['Firm1'])
    df_ties['Firm2'] = clean_stock_id(df_ties['Firm2'])
    df_ties['Year'] = pd.to_numeric(df_ties['Year'], errors='coerce').dropna().astype(int)
    return df_ties[df_ties['Firm1'] != df_ties['Firm2']].drop_duplicates()
copatent_ties = clean_ties(copatent_ties_raw)
all_ties = copatent_ties.copy() # Focusing on technical ties for this test
pre_existing_ties = pd.concat([all_ties, all_ties.rename(columns={'Firm1': 'Firm2', 'Firm2': 'Firm1'})]).drop_duplicates()
print(f" -> Created a database of {len(pre_existing_ties)} total ties.")

# --- Step 3: Identify Latent Ties and Create Controls ---
print("\nStep 3: Identifying Latent Ties and Create Controls...")
def find_latent_ties(moves_df, ties_df):
    if moves_df.empty or ties_df.empty: return pd.DataFrame()
    moves_df['Year'] = pd.to_numeric(moves_df['Year'], errors='coerce')
    ties_df['Year'] = pd.to_numeric(ties_df['Year'], errors='coerce')
    merged = pd.merge(moves_df.rename(columns={'Firm_B': 'Firm1'}), ties_df, on='Firm1', how='inner')
    merged = merged[merged['Year_y'].between(merged['Year_x'] - 3, merged['Year_x'] - 1)]
    latent = merged.rename(columns={'Year_x': 'Year', 'Firm2': 'Firm_C'})
    latent = latent[latent['Firm_A'] != latent['Firm_C']]
    return latent[['Year', 'Firm_A', 'Firm_C']].drop_duplicates()

latent_inv_dyads = find_latent_ties(inventor_moves, pre_existing_ties)
latent_technical_dyads = find_latent_ties(technical_exec_moves, pre_existing_ties)
latent_commercial_dyads = find_latent_ties(commercial_exec_moves, pre_existing_ties)

if not latent_inv_dyads.empty: latent_inv_dyads['LatentTie_Inv'] = 1
if not latent_technical_dyads.empty: latent_technical_dyads['LatentTie_Exec_Technical'] = 1
if not latent_commercial_dyads.empty: latent_commercial_dyads['LatentTie_Exec_Commercial'] = 1

dfs_to_merge = [df for df in [latent_inv_dyads, latent_technical_dyads, latent_commercial_dyads] if not df.empty]
if not dfs_to_merge: print("CRITICAL: No latent ties were identified. Exiting."); sys.exit()
cases = reduce(lambda left, right: pd.merge(left, right, on=['Year', 'Firm_A', 'Firm_C'], how='outer'), dfs_to_merge).fillna(0)
print(f" -> Identified {len(cases)} total 'case' dyads.")

print(" -> Generating control dyads...")
partner_exclusions = cases.groupby(['Year', 'Firm_A'])['Firm_C'].apply(set).to_dict()
all_firms_set = set(pd.unique(pre_existing_ties[['Firm1', 'Firm2']].values.ravel('K')))
controls_list = []
sample_size = min(len(cases), 50000)
sample_cases = cases.sample(n=sample_size, random_state=42)
for _, row in sample_cases.iterrows():
    year, firm_a = row['Year'], row['Firm_A']
    partners_to_exclude = partner_exclusions.get((year, firm_a), set())
    possible_controls = list(all_firms_set - partners_to_exclude - {firm_a})
    if possible_controls: controls_list.append({'Year': year, 'Firm_A': firm_a, 'Firm_C': np.random.choice(possible_controls)})
controls = pd.DataFrame(controls_list).drop_duplicates()
for col in ['LatentTie_Inv', 'LatentTie_Exec_Technical', 'LatentTie_Exec_Commercial']: controls[col] = 0
analytical_panel = pd.concat([cases, controls], ignore_index=True)
analytical_panel['dyad'] = analytical_panel['Firm_A'].astype(str) + '_' + analytical_panel['Firm_C'].astype(str)
print(f" -> Successfully created base analytical panel.")

# --- Step 4: Create Cumulative and Lagged Variables ---
print("\nStep 4: Creating Cumulative and Lagged Variables...")
analytical_panel.sort_values(['dyad', 'Year'], inplace=True)
for col in ['LatentTie_Inv', 'LatentTie_Exec_Technical', 'LatentTie_Exec_Commercial']:
    analytical_panel[f'{col}_cum{CUMULATIVE_WINDOW}yr'] = analytical_panel.groupby('dyad')[col].rolling(window=CUMULATIVE_WINDOW, min_periods=1).sum().reset_index(level=0, drop=True)
print(f" -> Created {CUMULATIVE_WINDOW}-year cumulative latent tie variables.")

# Focusing on Co-Patent ties at a 2-year lag, which was the most promising model
analytical_panel['Year_t2'] = analytical_panel['Year'] + 2
new_ties_t2 = copatent_ties.rename(columns={'Year':'Year_t2', 'Firm1':'Firm_A', 'Firm2':'Firm_C'})
new_ties_t2['NewCoPatentTie_t2'] = 1
analytical_panel = pd.merge(analytical_panel, new_ties_t2[['Year_t2', 'Firm_A', 'Firm_C', 'NewCoPatentTie_t2']], how='left', on=['Year_t2', 'Firm_A', 'Firm_C'])
analytical_panel['NewCoPatentTie_t2'] = analytical_panel['NewCoPatentTie_t2'].fillna(0)
print(f" -> Created dependent variable: NewCoPatentTie_t2")

# --- Step 5: Merge Controls and Finalize Panel ---
print("\nStep 5: Merging controls and finalizing panel...")
if not controls_df.empty:
    controls_df.rename(columns={'Stock ID': 'Stock-ID'}, inplace=True)
    analytical_panel = pd.merge(analytical_panel, controls_df.add_suffix('_A'), how='left', left_on=['Year', 'Firm_A'], right_on=['Year_A', 'Stock-ID_A'])
    analytical_panel = pd.merge(analytical_panel, controls_df.add_suffix('_C'), how='left', left_on=['Year', 'Firm_C'], right_on=['Year_C', 'Stock-ID_C'])
    analytical_panel['GeogDist'] = haversine_distance(analytical_panel['HQ_latitude_A'], analytical_panel['HQ_longitude_A'], analytical_panel['HQ_latitude_C'], analytical_panel['HQ_longitude_C'])
    analytical_panel['StratDist'] = np.sqrt((analytical_panel['Industry_Coord_X_A'] - analytical_panel['Industry_Coord_X_C'])**2 + (analytical_panel['Industry_Coord_Y_A'] - analytical_panel['Industry_Coord_Y_C'])**2)
    analytical_panel['TechDist'] = np.sqrt((analytical_panel['Knowledge Base (X)_A'] - analytical_panel['Knowledge Base (X)_C'])**2 + (analytical_panel['Knowledge Base (Y)_A'] - analytical_panel['Knowledge Base (Y)_C'])**2)
    analytical_panel['Industry_prox'] = (analytical_panel['Industry_A'] == analytical_panel['Industry_C']).astype(int)
    for col in ['Size', 'Age (years)', 'RnD Intensity']:
        if f'{col}_A' in analytical_panel.columns and f'{col}_C' in analytical_panel.columns:
            analytical_panel[f'{col.split(" ")[0]}_diff'] = np.abs(analytical_panel[f'{col}_A'] - analytical_panel[f'{col}_C'])
else:
    print(" -> Proceeding without firm-level control variables.")

# --- Step 6: Final Analysis ---
print("\nStep 6: Final Analysis...")
analytical_panel.set_index(['dyad', 'Year'], inplace=True)

iv_cumulative = [
    f'LatentTie_Inv_cum{CUMULATIVE_WINDOW}yr', 
    f'LatentTie_Exec_Technical_cum{CUMULATIVE_WINDOW}yr', 
    f'LatentTie_Exec_Commercial_cum{CUMULATIVE_WINDOW}yr'
]
control_vars = [col for col in analytical_panel.columns if '_diff' in col or '_prox' in col or 'Dist' in col]
iv_cumulative.extend(control_vars)

def run_model(y_var, X_vars, data, model_name):
    print(f"\n{'='*80}\n--- MODEL: {model_name} ---\n{'='*80}")
    final_df = data.dropna(subset=[y_var] + X_vars)
    if final_df.empty: print("CRITICAL: No data remained for this model specification."); return
    y = final_df[y_var]
    X = sm.add_constant(final_df[X_vars])
    try:
        model = PanelOLS(y, X, entity_effects=True, time_effects=True)
        results = model.fit(cov_type='clustered', cluster_entity=True)
        print(results)
    except Exception as e: print(f"Could not run model: {e}")

run_model(y_var='NewCoPatentTie_t2', X_vars=iv_cumulative, data=analytical_panel, model_name="DV: NewCoPatentTie_t2, IVs: Cumulative Technical vs. Commercial")

print("\n--- Process Finished Successfully! ---")