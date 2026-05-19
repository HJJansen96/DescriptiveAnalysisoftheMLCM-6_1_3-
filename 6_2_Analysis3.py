import os
import pandas as pd
import networkx as nx
from tqdm import tqdm
import time
import multiprocessing
from functools import partial
import statsmodels.formula.api as smf
import numpy as np
import gc

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# --- Main Paths ---
GRAPHS_DIR = r"C:\Users\hendr\Desktop\ZLDATA DATASETS\_collected_data\GRAPHs - 3 years"
SOURCE_DATA_DIR = r"C:\Users\hendr\Desktop\ZLDATA DATASETS\_collected_data"
OUTPUT_DIR = r"C:\Users\hendr\Desktop\ZLDATA DATASETS\_collected_data\ANALYSIS_OUTPUT"

# --- Analysis Years ---
START_YEAR = 2006
END_YEAR = 2021

# --- Parallel Processing ---
CPU_CORES_TO_USE = 2

# --- Industry Filter ---
FILTER_BY_INDUSTRY = True
HIGH_TECH_INDUSTRIES = [
    "计算机、通信和其他电子设备制造业",
    "汽车制造业",
    "医药制造业",
    "软件和信息技术服务业",
    "科技推广和应用服务业"
]

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def load_performance_data(year):
    """
    Loads and prepares all firm-level performance and control data for a specific year.
    """
    try:
        df_attr = pd.read_csv(os.path.join(SOURCE_DATA_DIR, "h7_basic_data.csv"), dtype="object", low_memory=False)
        df_patent = pd.read_csv(os.path.join(SOURCE_DATA_DIR, "master_patent_data.csv"), dtype="object", low_memory=False)
        df_overseas = pd.read_csv(os.path.join(SOURCE_DATA_DIR, "overseas_revenue_data.csv"), dtype="object", low_memory=False)
    except FileNotFoundError:
        return pd.DataFrame()

    for df in [df_attr, df_patent, df_overseas]:
        df.rename(columns={"统计截止日期": "cutoff_date", "证券代码": "company_id"}, inplace=True, errors='ignore')
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    df_attr['year'] = pd.to_numeric(df_attr['year'], errors='coerce')
    df_attr = df_attr[df_attr['year'] == year].copy()

    df_patent['patent_year'] = pd.to_numeric(df_patent.get('patent_year', df_patent.get('year')), errors='coerce')
    df_patent = df_patent[df_patent['patent_year'] == year].copy()
    
    df_main = df_attr[['company_id', 'industry_name', 'listing_date', 'equity_nature']].drop_duplicates(subset=['company_id'])
    df_main['is_soe'] = (df_main['equity_nature'] == '国企').astype(int)
    
    patent_counts = df_patent.groupby('matched_stock_code').size().reset_index(name='patent_applications')
    patent_counts.rename(columns={'matched_stock_code': 'company_id'}, inplace=True)

    df_rd = df_attr[['company_id', 'r&d_investment_intensity', 'r&d_personnel_ratio']].copy()
    df_rd.rename(columns={'r&d_investment_intensity': 'rd_investment_pct', 'r&d_personnel_ratio': 'rd_staff_pct'}, inplace=True)
    
    df_financial = df_attr[['company_id', 'operating_net_profit_margin', 'government_grants']].copy()
    
    df_overseas_year = df_overseas[pd.to_datetime(df_overseas.get('cutoff_date'), errors='coerce').dt.year == year]
    df_overseas_agg = df_overseas_year.groupby('company_id').agg(
        overseas_revenue=('收入金额（元）', lambda x: pd.to_numeric(x, errors='coerce').sum())
    ).reset_index()

    final_df = pd.merge(df_main, patent_counts, on='company_id', how='left')
    final_df = pd.merge(final_df, df_rd, on='company_id', how='left')
    final_df = pd.merge(final_df, df_financial, on='company_id', how='left')
    final_df = pd.merge(final_df, df_overseas_agg, on='company_id', how='left')

    for col in ['patent_applications', 'government_grants', 'overseas_revenue']:
        if col in final_df.columns:
            final_df[col] = final_df[col].fillna(0)

    for col in final_df.columns:
        if final_df[col].dtype == 'object' and col not in ['company_id', 'industry_name', 'listing_date', 'equity_nature']:
            final_df[col] = pd.to_numeric(final_df[col], errors='coerce')

    final_df['year'] = year  # <--- ADD THIS LINE

    return final_df


def get_micro_level_partners(G, firm_node):
    """
    Finds all other firms connected to a given firm via micro-level ties.
    """
    potential_partners = set()
    
    people_in_firm = set()
    departments = {n for n in G.neighbors(firm_node) if G.nodes[n].get('type') == 'department'}
    for dept in departments:
        for person in G.neighbors(dept):
            if G.nodes[person].get('layer') == 'micro':
                people_in_firm.add(person)

    for person in people_in_firm:
        for partner in G.neighbors(person):
            if G.nodes[partner].get('layer') == 'micro' and partner not in people_in_firm:
                for dept_or_firm in G.neighbors(partner):
                    if G.nodes[dept_or_firm].get('type') == 'department':
                        for other_firm in G.neighbors(dept_or_firm):
                            if G.nodes[other_firm].get('type') == 'firm' and other_firm != firm_node:
                                potential_partners.add(other_firm)
                                break
    return potential_partners


def calculate_tie_exploitation_metrics(G, year, next_G=None, next_next_G=None):
    """
    Calculates the tie conversion rate for each firm over a 3-year window.
    A potential tie in Year T is "converted" if it becomes an actual tie in T+1 or T+2.
    """
    metrics = []
    firm_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'firm']
    
    for firm_node in tqdm(firm_nodes, desc=f"    Tie Metrics for {year}", leave=False):
        firm_id = G.nodes[firm_node].get('firm_id')
        
        potential_partners = get_micro_level_partners(G, firm_node)
        
        converted_ties = 0
        
        # Aggregate actual partners from T+1 and T+2
        actual_partners_in_future = set()
        
        # Get partners from T+1 graph
        if next_G and next_G.has_node(firm_node):
            partners_t1 = {
                n for n in next_G.neighbors(firm_node)
                if next_G.nodes[n].get('type') == 'firm'
            }
            actual_partners_in_future.update(partners_t1)
            
        # Get partners from T+2 graph
        if next_next_G and next_next_G.has_node(firm_node):
            partners_t2 = {
                n for n in next_next_G.neighbors(firm_node)
                if next_next_G.nodes[n].get('type') == 'firm'
            }
            actual_partners_in_future.update(partners_t2)

        # A tie is converted if a potential partner appears in the set of future partners
        if potential_partners:
            converted_ties = len(potential_partners & actual_partners_in_future)
        
        tie_conversion_rate = 0.0
        if len(potential_partners) > 0:
            tie_conversion_rate = converted_ties / len(potential_partners)
            
        metrics.append({
            'company_id': firm_id,
            'year': year,
            'potential_partners': len(potential_partners),
            'converted_ties': converted_ties,
            'tie_conversion_rate': tie_conversion_rate,
        })
        
    return pd.DataFrame(metrics)


def calculate_university_conversion_metrics(G, year, next_G=None, next_next_G=None):
    """
    Calculates the conversion rate of informal executive-university ties into 
    formal R&D-university collaborations.
    """
    metrics = []
    firm_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'firm']
    
    for firm_node in tqdm(firm_nodes, desc=f"  Uni Metrics for {year}", leave=False):
        firm_id = G.nodes[firm_node].get('firm_id')
        
        # 1. Find potential university partners via informal executive ties
        potential_university_partners = set()
        departments = {n for n in G.neighbors(firm_node) if G.nodes[n].get('type') == 'department'}
        for dept in departments:
            executives = {n for n in G.neighbors(dept) if G.nodes[n].get('type') == 'executive'}
            for exe in executives:
                # Find universities linked by 'alumni_tie'
                for neighbor in G.neighbors(exe):
                    if G.nodes[neighbor].get('type') == 'university':
                        potential_university_partners.add(neighbor)
        
        # 2. Find actual formal R&D collaborations in future years
        actual_university_partners_in_future = set()
        rd_dept_node = f"dept:{firm_id}:r&d"

        # Check in T+1 graph
        if next_G and next_G.has_node(rd_dept_node):
            for partner in next_G.neighbors(rd_dept_node):
                if next_G.nodes[partner].get('type') == 'university':
                    actual_university_partners_in_future.add(partner)

        # Check in T+2 graph
        if next_next_G and next_next_G.has_node(rd_dept_node):
            for partner in next_next_G.neighbors(rd_dept_node):
                if next_next_G.nodes[partner].get('type') == 'university':
                    actual_university_partners_in_future.add(partner)

        # 3. Calculate the conversion rate
        converted_ties = 0
        if potential_university_partners:
            converted_ties = len(potential_university_partners & actual_university_partners_in_future)
        
        conversion_rate = 0.0
        if len(potential_university_partners) > 0:
            conversion_rate = converted_ties / len(potential_university_partners)

        metrics.append({
            'company_id': firm_id,
            'year': year,
            'potential_university_partners': len(potential_university_partners),
            'converted_university_ties': converted_ties,
            'university_conversion_rate': conversion_rate,
        })
        
    return pd.DataFrame(metrics)


def select_sample_firms():
    """
    Selects a sample of firms.
    """
    print("--- Selecting a sample of firms for analysis ---")
    attr_file = os.path.join(SOURCE_DATA_DIR, "h7_basic_data.csv")
    if not os.path.exists(attr_file): 
        print(f"  -> ERROR: Attribute file not found at {attr_file}")
        return set()
        
    df_attr = pd.read_csv(attr_file, dtype="object", low_memory=False)
    df_attr.columns = [str(c).strip().lower().replace(" ", "_") for c in df_attr.columns]
    df_ht = df_attr[df_attr['industry_name'].isin(HIGH_TECH_INDUSTRIES)].copy()
    firm_timeseries = df_ht.groupby('company_id').size().reset_index(name='timeseries_length')
    firm_to_industry = df_ht[['company_id', 'industry_name']].drop_duplicates()
    firm_timeseries = pd.merge(firm_timeseries, firm_to_industry, on='company_id')
    
    selected_firms_df = pd.concat([
        firm_timeseries[firm_timeseries['industry_name'] == industry].nlargest(65, 'timeseries_length')
        for industry in HIGH_TECH_INDUSTRIES
    ])
    
    selected_ids = set(selected_firms_df['company_id'])
    print(f"  -> Selected {len(selected_ids)} firms across {len(HIGH_TECH_INDUSTRIES)} industries.")
    return selected_ids


def process_single_year(year, firm_sample_ids):
    """
    Worker function to process a single year with added diagnostics for a 3-year window.
    """
    print(f"\n--- [DIAGNOSTIC START] Processing Year: {year} ---")
    
    # Define paths for all three required graph files
    graph_file = os.path.join(GRAPHS_DIR, f"network_{year}_{year}.graphml")
    next_graph_file = os.path.join(GRAPHS_DIR, f"network_{year+1}_{year+1}.graphml")
    next_next_graph_file = os.path.join(GRAPHS_DIR, f"network_{year+2}_{year+2}.graphml")

    # Check if all three files exist
    graph_found = os.path.exists(graph_file)
    next_graph_found = os.path.exists(next_graph_file)
    next_next_graph_found = os.path.exists(next_next_graph_file)
    
    print(f"  -> Checking for T graph: {os.path.basename(graph_file)} ... Found: {graph_found}")
    print(f"  -> Checking for T+1 graph: {os.path.basename(next_graph_file)} ... Found: {next_graph_found}")
    print(f"  -> Checking for T+2 graph: {os.path.basename(next_next_graph_file)} ... Found: {next_next_graph_found}")

    if not all([graph_found, next_graph_found, next_next_graph_found]):
        print(f"  -> FAILURE: Missing one or more graph files. Skipping year {year}.")
        print(f"--- [DIAGNOSTIC END] Year: {year} ---")
        return None
        
    print(f"  -> SUCCESS: All graph files found. Loading...")
    G = nx.read_graphml(graph_file)
    next_G = nx.read_graphml(next_graph_file)
    next_next_G = nx.read_graphml(next_next_graph_file) # Load the T+2 graph
    print(f"  -> Graphs for {year}, {year+1}, and {year+2} loaded successfully.")

    df_performance = load_performance_data(year)
    if df_performance.empty:
        print(f"  -> FAILURE: No performance data loaded for year {year}. Skipping.")
        print(f"--- [DIAGNOSTIC END] Year: {year} ---")
        return None
    print(f"  -> Loaded {len(df_performance)} total performance records for {year}.")
        
    initial_count = len(df_performance)
    df_performance = df_performance[df_performance['company_id'].isin(firm_sample_ids)]
    print(f"  -> Filtered to {len(df_performance)} firms from the sample (out of {initial_count}).")
    
    if df_performance.empty:
        print(f"  -> FAILURE: No firms from the sample were found in this year's performance data. Skipping year {year}.")
        print(f"--- [DIAGNOSTIC END] Year: {year} ---")
        return None

    # Calculate firm-to-firm tie exploitation metrics
    df_firm_network = calculate_tie_exploitation_metrics(G, year, next_G, next_next_G)
    
    # NEW: Calculate firm-to-university tie exploitation metrics
    df_uni_network = calculate_university_conversion_metrics(G, year, next_G, next_next_G)
    
    # Merge all dataframes together
    df_final = pd.merge(df_performance, df_firm_network, on=['company_id', 'year'], how='inner')
    if not df_uni_network.empty:
        df_final = pd.merge(df_final, df_uni_network, on=['company_id', 'year'], how='left')
        # Fill NA for university metrics if some firms had no potential ties
        for col in ['potential_university_partners', 'converted_university_ties', 'university_conversion_rate']:
            if col in df_final.columns:
                df_final[col] = df_final[col].fillna(0)
    
    del G, next_G, next_next_G
    gc.collect()
    
    print(f"  -> SUCCESS: Year {year} processed successfully.")
    print(f"--- [DIAGNOSTIC END] Year: {year} ---")
    return df_final


def run_analysis_pipeline():
    """
    Main pipeline to run revised tie exploitation analysis using absolute tie counts.
    """
    print("="*80)
    print("STARTING TIE EXPLOITATION ANALYSIS PIPELINE")
    print("="*80)
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    firm_sample_ids = select_sample_firms()
    if not firm_sample_ids: return

    years_to_process = list(range(START_YEAR, END_YEAR - 2))
    
    cores = CPU_CORES_TO_USE if CPU_CORES_TO_USE else max(1, os.cpu_count() - 1)
    print(f"Using {cores} CPU cores for parallel processing...")

    worker_func = partial(process_single_year, firm_sample_ids=firm_sample_ids)

    with multiprocessing.Pool(processes=cores) as pool:
        results = list(tqdm(pool.imap(worker_func, years_to_process), total=len(years_to_process), desc="Overall Progress"))

    yearly_dataframes = [df for df in results if df is not None]

    if not yearly_dataframes:
        print("No data was generated. Halting before regression.")
        return
        
    panel_df = pd.concat(yearly_dataframes, ignore_index=True)
    panel_df.sort_values(by=['company_id', 'year'], inplace=True)
    
    panel_output_file = os.path.join(OUTPUT_DIR, f"panel_dataset_TIE_EXPLOITATION_{START_YEAR}-{END_YEAR-1}.csv")
    panel_df.to_csv(panel_output_file, index=False, encoding='utf-8-sig')
    print(f"\nSUCCESS: Saved final panel dataset to {os.path.basename(panel_output_file)}")

    print("\n" + "="*80)
    print("RUNNING REVISED REGRESSION MODELS (ABSOLUTE & LOG COUNT VARIATIONS)")
    print("="*80)

    df = panel_df.copy()
    for col in ['patent_applications', 'overseas_revenue']:
        df[f'{col}_log'] = np.log1p(df[col])
    
    # --- DATA PREPARATION FOR REGRESSION ---

    # 1. Create lagged versions of the absolute tie count
    df['converted_ties_lag1'] = df.groupby('company_id')['converted_ties'].shift(1)
    df['converted_ties_lag3'] = df.groupby('company_id')['converted_ties'].shift(3)

    # 2. Create log-transformed versions for an alternative functional form
    df['converted_ties_log_lag1'] = np.log1p(df['converted_ties_lag1'])
    df['converted_ties_log_lag3'] = np.log1p(df['converted_ties_lag3'])

    # 3. Create lagged control variables
    df['patent_applications_log_lag1'] = df.groupby('company_id')['patent_applications_log'].shift(1)
    control_vars = ['rd_investment_pct', 'is_soe', 'government_grants', 'potential_partners', 'industry_name']
    for var in control_vars:
        df[f'{var}_lag1'] = df.groupby('company_id')[var].shift(1)
        
    # 4. Create industry-year fixed effect and clean data
    df['industry_year'] = df.get('industry_name_lag1', '') + "_" + df['year'].astype(str)
    
    # Drop rows with NAs in ANY of the variables we might use for any model
    all_possible_lagged_vars = [
        'converted_ties_lag1', 'converted_ties_lag3',
        'converted_ties_log_lag1', 'converted_ties_log_lag3',
        'patent_applications_log_lag1'
    ] + [f'{v}_lag1' for v in control_vars]
    df.dropna(subset=all_possible_lagged_vars, inplace=True)

    # 5. Standardize continuous control variables
    continuous_controls = ['rd_investment_pct_lag1', 'government_grants_lag1', 'potential_partners_lag1']
    for var in continuous_controls:
        mean, std = df[var].mean(), df[var].std()
        if std > 0:
            df[f'{var}_std'] = (df[var] - mean) / std
        else:
            df[f'{var}_std'] = 0

    all_results_summary = []
    dependent_vars = ['patent_applications_log', 'operating_net_profit_margin', 'overseas_revenue_log']
    
    # --- MODEL FITTING ---
    
    # Define the different model specifications to test
    model_specs = [
        {'name': 'Absolute Count (1-Year Lag)', 'predictor': 'converted_ties_lag1'},
        {'name': 'Log Count (1-Year Lag)',       'predictor': 'converted_ties_log_lag1'},
        {'name': 'Absolute Count (3-Year Lag)', 'predictor': 'converted_ties_lag3'},
        {'name': 'Log Count (3-Year Lag)',       'predictor': 'converted_ties_log_lag3'}
    ]

    for spec in model_specs:
        print("\n" + "#"*80)
        print(f"# FITTING MODELS FOR SPECIFICATION: {spec['name'].upper()}")
        print("#"*80)
        
        main_predictor = spec['predictor']
        
        for dep_var in dependent_vars:
            std_control_terms = "rd_investment_pct_lag1_std + government_grants_lag1_std + potential_partners_lag1_std"
            base_formula = f"{main_predictor} * is_soe_lag1 + {std_control_terms} + C(company_id) + C(industry_year)"
            
            if dep_var in ['operating_net_profit_margin', 'overseas_revenue_log']:
                formula = f"{dep_var} ~ {base_formula} + patent_applications_log_lag1"
            else:
                formula = f"{dep_var} ~ {base_formula}"
                
            print(f"\n--- Fitting Model for: {dep_var} ({spec['name']}) ---")
            print(formula)
            try:
                model = smf.ols(formula=formula, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['company_id']})
                print(model.summary())
                all_results_summary.append(f"MODEL: {spec['name']} | DV: {dep_var}\n\n" + str(model.summary()) + "\n\n")
            except Exception as e:
                print(f"ERROR: Could not fit model. Reason: {e}")

    # --- SAVE RESULTS ---
    results_output_file = os.path.join(OUTPUT_DIR, "regression_results_TIE_EXPLOITATION_REVISED.txt")
    with open(results_output_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\nREVISED REGRESSION ANALYSIS (ABSOLUTE & LOG COUNT MODELS)\n" + "="*80 + "\n\n")
        for summary in all_results_summary:
            f.write(summary)
            f.write("\n" + "="*80 + "\n\n")
    print(f"\nSUCCESS: Saved revised regression results to {os.path.basename(results_output_file)}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_analysis_pipeline()
