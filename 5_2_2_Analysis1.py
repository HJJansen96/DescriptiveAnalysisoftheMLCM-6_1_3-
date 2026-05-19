import pandas as pd
import numpy as np
import statsmodels.api as sm

print("--- Starting H6 Complete & Consolidated Analysis (Final Version) ---")

try:
    # --- Step 1: Configuration & Loading of 5 Raw Data Files ---
    print("Step 1: Loading all 5 raw data files...")
    patents_file = r'C:\Users\hendr\Desktop\ZLDATA DATASETS\07 THIS ONE 全国专利及引用被引用数据1985-2024年\MASTER_ALL_MATCHED_PATENTS - Enriched.csv'
    politics_file = r'C:\Users\hendr\Desktop\ZLDATA DATASETS\17 上市公司高管政治关联数据结果+计算代码2008-2021年\政治背景数据.csv'
    party_org_file = r'C:\Users\hendr\Desktop\ZLDATA DATASETS\18 THIS ONE 上市公司党建企业设立党组织数据2009-2021年\2000-2021年上市公司设立党组织数据.csv'
    subsidies_file = r'C:\Users\hendr\Desktop\ZLDATA DATASETS\19 （更新）上市公司政府补助、政府补贴数据（2007-2022年）\政府补助.csv'
    location_file = r'C:\Users\hendr\Desktop\ZLDATA DATASETS\20 上市公司自贸区试点城市数据2009-2021年\包括自变量样本.csv'

    patents_df = pd.read_csv(patents_file)
    politics_df = pd.read_csv(politics_file)
    party_org_df = pd.read_csv(party_org_file, low_memory=False)
    subsidies_df = pd.read_csv(subsidies_file)
    location_df = pd.read_csv(location_file)
    print("All files loaded successfully.")
    
    # --- Step 2: Data Preparation & Merging ---
    print("Step 2: Preparing and merging data...")
    location_df.rename(columns={'code': 'stkcd'}, inplace=True)
    location_df['year'] = location_df['year'].astype(int)
    base_df = location_df[['stkcd', 'year', 'IndustryCode', 'Soe', 'Size', 'Age', 'FTZ']].copy()
    base_df.rename(columns={'FTZ': 'in_special_zone'}, inplace=True)
    patents_df.rename(columns={'matched_stock_code': 'stkcd', 'patent_year': 'year', '被引证次数': 'citations_received'}, inplace=True)
    patents_df['year'] = pd.to_numeric(patents_df['year'], errors='coerce').dropna().astype(int)
    patent_agg = patents_df.groupby(['stkcd', 'year']).agg(patent_count=('stkcd', 'size'), total_citations_received=('citations_received', 'sum')).reset_index()
    politics_df.rename(columns={'证券代码': 'stkcd', '年份': 'year'}, inplace=True)
    connection_cols = ['政治背景_行政层级', '政治背景_任职机构类别', '政治背景_任职状态', '政治背景_任职机构层级']
    for col in connection_cols: politics_df[col] = politics_df[col].astype(str)
    politics_df['has_connection'] = (politics_df[connection_cols].ne('99') & politics_df[connection_cols].ne('98')).any(axis=1)
    politics_agg = politics_df.groupby(['stkcd', 'year'])['has_connection'].max().astype(int).reset_index()
    politics_agg.rename(columns={'has_connection': 'political_connection_dummy'}, inplace=True)
    party_org_df.rename(columns={'证券代码': 'stkcd', '年': 'year', '是否建立党组织': 'party_org_dummy'}, inplace=True)
    party_agg = party_org_df[['stkcd', 'year', 'party_org_dummy']].copy()
    party_agg.dropna(subset=['stkcd', 'year'], inplace=True)
    party_agg['year'] = party_agg['year'].astype(int)
    subsidies_df['stkcd'] = subsidies_df['stkcd'].astype(str).str.extract(r'(\d{6})|(\d+)').ffill(axis=1)[0]
    subsidies_df.dropna(subset=['stkcd'], inplace=True)
    subsidies_df['stkcd'] = subsidies_df['stkcd'].astype(int)
    subsidies_df['year'] = pd.to_numeric(subsidies_df['year'], errors='coerce').dropna().astype(int)
    subsidies_agg = subsidies_df[['stkcd', 'year', '政府补助']].copy()
    subsidies_agg.rename(columns={'政府补助': 'government_subsidy'}, inplace=True)
    final_df = pd.merge(base_df, patent_agg, on=['stkcd', 'year'], how='left')
    final_df = pd.merge(final_df, politics_agg, on=['stkcd', 'year'], how='left')
    final_df = pd.merge(final_df, party_agg, on=['stkcd', 'year'], how='left')
    final_df = pd.merge(final_df, subsidies_agg, on=['stkcd', 'year'], how='left')
    fill_zeros = {'patent_count': 0, 'total_citations_received': 0, 'political_connection_dummy': 0, 'party_org_dummy': 0, 'government_subsidy': 0}
    final_df.fillna(fill_zeros, inplace=True)
    final_df.dropna(subset=['IndustryCode'], inplace=True)
    print("Data preparation and merge complete.")

    # --- Step 3: Create Analysis Variables ---
    print("Step 3: Creating analysis variables...")
    final_df = final_df[final_df['government_subsidy'] >= 0].copy()
    final_df['log_subsidy'] = np.log1p(final_df['government_subsidy'])
    final_df['log_citations_received'] = np.log1p(final_df['total_citations_received'])
    final_df['interaction_term'] = final_df['political_connection_dummy'] * final_df['party_org_dummy']
    final_df['sub_x_pol_exec'] = final_df['log_subsidy'] * final_df['political_connection_dummy']
    final_df['htiz_x_pol_exec'] = final_df['in_special_zone'] * final_df['political_connection_dummy']
    high_tech_codes = ['I64', 'I65', 'M73', 'M74', 'C26', 'C27', 'C38', 'C39', 'C40']
    final_df['is_hightech'] = final_df['IndustryCode'].isin(high_tech_codes).astype(int)
    industry_dummies = pd.get_dummies(final_df['IndustryCode'], prefix='industry', drop_first=True, dtype=int)
    final_df = pd.concat([final_df, industry_dummies], axis=1)

    # --- PART A: MODERATION ANALYSIS (Full Sample) ---
    print("\n\n--- PART A: MODERATION ANALYSIS (Full Sample) ---")
    controls = ['Soe', 'Size', 'Age']
    y_qual = final_df['log_citations_received']
    
    X_mod1 = sm.add_constant(final_df[['log_subsidy', 'political_connection_dummy', 'sub_x_pol_exec'] + controls])
    model_mod1 = sm.OLS(y_qual, X_mod1, missing='drop').fit(cov_type='HC3')
    print("\n--- Model A1: Patent Quality ~ Subsidies * Executive Connections ---")
    print(model_mod1.summary())

    X_mod2 = sm.add_constant(final_df[['in_special_zone', 'political_connection_dummy', 'htiz_x_pol_exec'] + controls])
    model_mod2 = sm.OLS(y_qual, X_mod2, missing='drop').fit(cov_type='HC3')
    print("\n--- Model A2: Patent Quality ~ HTIZ Location * Executive Connections ---")
    print(model_mod2.summary())

    # --- PART B: SUB-SAMPLE ANALYSIS (High-Tech vs. Non-High-Tech) ---
    print("\n\n--- PART B: SUB-SAMPLE ANALYSIS ---")
    df_hightech = final_df[final_df['is_hightech'] == 1]
    df_non_hightech = final_df[final_df['is_hightech'] == 0]
    
    y_ht = df_hightech['log_citations_received']
    X_ht = sm.add_constant(df_hightech[['log_subsidy', 'political_connection_dummy', 'sub_x_pol_exec'] + controls])
    model_ht = sm.OLS(y_ht, X_ht, missing='drop').fit(cov_type='HC3')
    print(f"\n--- Model B1: HIGH-TECH FIRMS: Patent Quality ~ Subsidies * Executive Connections ---")
    print(model_ht.summary())

    y_nht = df_non_hightech['log_citations_received']
    X_nht = sm.add_constant(df_non_hightech[['log_subsidy', 'political_connection_dummy', 'sub_x_pol_exec'] + controls])
    model_nht = sm.OLS(y_nht, X_nht, missing='drop').fit(cov_type='HC3')
    print(f"\n--- Model B2: NON-HIGH-TECH FIRMS: Patent Quality ~ Subsidies * Executive Connections ---")
    print(model_nht.summary())

    # --- PART C: ADDITIONAL DIRECT MODELS ---
    print("\n\n--- PART C: ADDITIONAL DIRECT MODELS ---")
    
    # New Model 1: How do political connections affect subsidies? (With FULL industry controls)
    print("\n--- Model C1: How Political Connections Affect Subsidies (OLS with Full Controls) ---")
    y_sub = final_df['log_subsidy']
    X_sub = sm.add_constant(final_df[['political_connection_dummy', 'party_org_dummy', 'interaction_term', 'Soe', 'Size', 'Age'] + list(industry_dummies.columns)])
    model_sub = sm.OLS(y_sub, X_sub, missing='drop').fit(cov_type='HC3')
    print(model_sub.summary())

    # New Model 2: How does location affect political connections? (SIMPLIFIED controls to ensure it runs)
    print("\n--- Model C2: How Location Affects Political Connections (Logit with Simple Controls) ---")
    y_pol = final_df['political_connection_dummy']
    # NOTE: Using a simplified model (no industry dummies) to ensure convergence.
    X_pol_simple = sm.add_constant(final_df[['in_special_zone', 'Soe', 'Size', 'Age']])
    model_pol = sm.Logit(y_pol, X_pol_simple, missing='drop').fit()
    print(model_pol.summary())

    print("\n--- Analysis Complete ---")

except FileNotFoundError as e:
    print(f"ERROR: A file was not found: {e}. Please ensure the full path is correct.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")