import os
import re
import ast
import hashlib
import pandas as pd
import networkx as nx
from tqdm import tqdm
from collections import defaultdict

# ======================================================================
# Configuration
# ======================================================================
START_YEAR = 2019
END_YEAR = 2021
BASE_PATH = r"C:\Users\hendr\Desktop\ZLDATA DATASETS\_collected_data"

# Path to the university translation map file (created by the translator script)
UNIVERSITY_MAP_FILE = os.path.join(BASE_PATH, "university_translation_map.csv")

# Safety caps (tune if you run out of RAM)
MAX_DEDUP_PAIRS = 2_500_000  # None to disable dedup tracking
MAX_EXEC_PER_DEPT = 30       # max execs to fully clique inside a dept (deterministic slice)

# ======================================================================
# Helpers
# ======================================================================
def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df.loc[:, ~df.columns.duplicated()]

_slug_rx = re.compile(r"[\s\W]+", re.UNICODE)
def slugify(x: str) -> str:
    if pd.isna(x): return ""
    s = str(x).strip().lower()
    s = _slug_rx.sub("_", s).strip("_")
    return s

LIST_SEPARATORS = [";", "|", ","]
def parse_listish(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    for sep in LIST_SEPARATORS:
        if sep in s:
            return [p.strip() for p in s.split(sep) if p.strip()]
    return [s]

DEPT_LABELS = [
    "Board of Directors",
    "Board Committee",
    "Executive Board / C-Suite",
    "Compliance & Governance",
    "Supervisory Board",
    "Party & Union Organization",
    "R&D",
]
DEPT_SLUGS = {lbl: slugify(lbl) for lbl in DEPT_LABELS}

POSITION_MAP = [
    (re.compile(r"party|union|党委|工会|书记|统战"), "Party & Union Organization"),
    (re.compile(r"supervis|监事"), "Supervisory Board"),
    (re.compile(r"board\s*of\s*directors|director(?!\s*of\s*.*)|董事|chair|主席"), "Board of Directors"),
    (re.compile(r"committee|提名|薪酬|审计|战略|风险|治理"), "Board Committee"),
    (re.compile(r"ceo|coo|cfo|cto|cmo|chief|executive|总裁|经理|高管|副总裁|vp"), "Executive Board / C-Suite"),
    (re.compile(r"compliance|governance|法务|合规"), "Compliance & Governance"),
    (re.compile(r"r\s*&\s*d|rnd|研发|研究|技术|science|lab"), "R&D"),
]

def map_position_to_department(position):
    if not position: return None
    p = str(position).lower()
    for rx, dept in POSITION_MAP:
        if rx.search(p):
            return dept
    return "Executive Board / C-Suite"

def firm_key(cid: str) -> str: return f"firm:{cid}"
def dept_key(cid: str, lbl: str) -> str: return f"dept:{cid}:{DEPT_SLUGS[lbl]}"
def exec_key(cid: str, pid: str) -> str: return f"exec:{cid}:{pid}"
def person_key_from_name(name: str) -> str:
    """Deterministic person id from name string."""
    if name is None: name = ""
    n = str(name).strip().lower()
    h = hashlib.md5(n.encode("utf-8")).hexdigest()[:12]
    return f"person:{h}"
def inventor_person_key(cid: str, name: str) -> str:
    """Alias utility if you want person keyed with company context (not used for dedup)."""
    return f"person:{slugify(name)}:{cid}"
def university_key(name: str) -> str: return f"uni:{slugify(name)}"

GOV_KEY = "government"

def normalize_cid_raw(val):
    if val is None or (isinstance(val, float) and pd.isna(val)): return None
    s = str(val).strip()
    if re.fullmatch(r'\d+\.0+', s):
        s = s.split('.')[0]
    return s

def has_edge_of_type(G, u, v, etype):
    if not G.has_edge(u, v): return False
    data = G.get_edge_data(u, v, default={})
    if not data: return False
    if isinstance(data, dict):
        for k, attrs in data.items():
            if isinstance(attrs, dict) and attrs.get("type") == etype:
                return True
        if data.get("type") == etype:
            return True
    else:
        try:
            if data.get("type") == etype:
                return True
        except Exception:
            pass
    return False

def add_unique_edge(G, u, v, etype, **attrs):
    if u == v: return
    if has_edge_of_type(G, u, v, etype): return
    a = dict(attrs)
    a["type"] = etype
    G.add_edge(u, v, **a)

# ======================================================================
# Fixed inventor collaboration handling (person nodes, stable ids)
# ======================================================================
def process_inventor_collaborations(G, df_micro, firm_ids_set, pat_map=None):
    """
    Robust inventor handling:
     - create stable inventor nodes (type='inventor', key=person_key_from_name(name))
     - collect all (company, year) appearances for each inventor within the window
       (we include rows from START_YEAR-6 .. END_YEAR so previous employments within
        the 6-year lookback are captured)
     - attach inventor -> dept(firm,R&D) edges (affiliated_with) and inventor -> firm (member_of),
       with first_year / last_year attributes
     - build complete co-inventor cliques per publication row (always create pair edges
       when two names appear on the same row/publication)
    """
    print("Processing inventor collaborations...")

    # defensive normalization
    df_micro = normalize_cols(df_micro).copy()

    # filter timeframe to include previous 6 years
    year_col = None
    for c in df_micro.columns:
        if c.lower() == "year":
            year_col = c
            break
    if year_col:
        df_micro["__year_num"] = pd.to_numeric(df_micro[year_col], errors="coerce")
        df_micro = df_micro[(df_micro["__year_num"] >= (START_YEAR - 6)) & (df_micro["__year_num"] <= END_YEAR)]
        print(f"  -> Filtered network_micro_data to {len(df_micro)} rows for years {START_YEAR-6}..{END_YEAR}")
    else:
        # no year column: operate on full df_micro (but we won't be able to compute first/last years)
        df_micro["__year_num"] = pd.NA
        print("  -> No 'year' column found in micro data; proceeding without year constraints.")

    # robustly detect columns
    inv_name_col = next((c for c in df_micro.columns if "name" in c.lower() and "inventor" in c.lower()), None)
    partner_name_col = next((c for c in df_micro.columns if "name" in c.lower() and "partner" in c.lower()), None)
    inv_id_col = next((c for c in df_micro.columns if ("stock" in c.lower() or "id" in c.lower()) and "inventor" in c.lower()), None)
    partner_id_col = next((c for c in df_micro.columns if ("stock" in c.lower() or "id" in c.lower()) and "partner" in c.lower()), None)
    pub_col = next((c for c in df_micro.columns if "publication" in c.lower() and ("num" in c.lower() or "no" in c.lower() or "number" in c.lower())), None)

    if not inv_name_col or not partner_name_col or not pub_col:
        print("  -> ERROR: Could not detect inventor/partner/publication columns in micro data.")
        print(f"     detected: inv_name={inv_name_col}, partner_name={partner_name_col}, pub={pub_col}")
        return 0

    print(f"  -> using columns: inv='{inv_name_col}', partner='{partner_name_col}', inv_id='{inv_id_col}', partner_id='{partner_id_col}', pub='{pub_col}'")

    # optionally merge patent matched_stock_code to help resolve company ids
    df_coll = df_micro.copy()
    if pat_map is not None:
        pat_map = normalize_cols(pat_map)
        if "publication_number" in pat_map.columns and "matched_stock_code" in pat_map.columns:
            df_coll = df_coll.merge(
                pat_map[["publication_number", "matched_stock_code"]],
                left_on=pub_col, right_on="publication_number", how="left"
            )

    # bookkeeping structures
    pub_to_persons = defaultdict(set)                       # publication -> set(person_keys)
    person_company_years = defaultdict(lambda: defaultdict(set))  # person_key -> {cid -> set(years)}
    all_inventors = set()  # Track all inventors we encounter

    def resolve_company(row, col):
        """Resolve canonical company id using stock-id column or matched_stock_code fallback."""
        cid = None
        if col and col in row and not pd.isna(row[col]) and str(row[col]).strip() != "":
            cid = normalize_cid_raw(row[col])
        if (cid is None or cid == "") and "matched_stock_code" in row and not pd.isna(row["matched_stock_code"]):
            cid = normalize_cid_raw(row["matched_stock_code"])
        return cid

    # 1) scan rows, create person nodes and collect (cid,year) facts
    for _, row in tqdm(df_coll.iterrows(), total=len(df_coll), desc="  - scanning micro rows"):
        pub = row.get(pub_col)
        a_name = row.get(inv_name_col)
        b_name = row.get(partner_name_col)
        a_cid = resolve_company(row, inv_id_col)
        b_cid = resolve_company(row, partner_id_col)
        year_val = row.get("__year_num")
        try:
            year_val = int(year_val) if pd.notna(year_val) else None
        except Exception:
            year_val = None

        persons_here = []
        if pd.notna(a_name) and str(a_name).strip():
            pk = person_key_from_name(a_name)
            persons_here.append((pk, str(a_name).strip(), a_cid, year_val))
        if pd.notna(b_name) and str(b_name).strip():
            pk = person_key_from_name(b_name)
            persons_here.append((pk, str(b_name).strip(), b_cid, year_val))

        # if neither name present skip
        if not persons_here:
            continue

        # MODIFIED: Be more permissive - include rows even if they don't directly link to roster firms
        # This allows for external collaborations that should still be captured
        for pk, nm, cid, y in persons_here:
            # create inventor node (type='inventor') — important: use 'inventor' so vis builder picks them up
            if not G.has_node(pk):
                G.add_node(pk, type="inventor", layer="micro", name=str(nm))
                all_inventors.add(pk)
            
            # record company+year facts (even if not in roster - we'll track all affiliations)
            if cid:
                person_company_years[pk][cid].add(y if y is not None else -1)
            
            # add to publication group (always by person key)
            pub_to_persons[pub].add(pk)

    print(f"  -> Found {len(all_inventors)} unique inventors across {len(pub_to_persons)} publications")

    # 2) After scanning, attach each inventor to each R&D dept / firm found, with year metadata
    created_aff_with = 0
    created_member_of = 0
    for pk, cid_years in person_company_years.items():
        # compute list and primary firm (most recent appearance)
        firm_list = list(cid_years.keys())
        # choose primary = company with max(last_year)
        primary = None
        primary_max_year = -9999
        for cid in firm_list:
            years = [y for y in cid_years[cid] if isinstance(y, int) and y >= 0]
            maxy = max(years) if years else -1
            if maxy > primary_max_year:
                primary_max_year = maxy
                primary = cid

        # set attributes on inventor node
        if G.has_node(pk):
            G.nodes[pk]["firm_ids"] = "|".join(firm_list)  # Convert list to string for GraphML compatibility
            if primary:
                G.nodes[pk]["firm_id"] = primary

        # create edges to R&D (affiliated_with) and to firm (member_of) - only for roster firms
        for cid in firm_list:
            if cid not in firm_ids_set:  # Only create edges to roster firms
                continue
                
            years = cid_years[cid]
            # normalize year stats
            yrs_valid = sorted([y for y in years if isinstance(y, int) and y >= 0])
            first_y = yrs_valid[0] if yrs_valid else None
            last_y = yrs_valid[-1] if yrs_valid else None
            rd = dept_key(cid, "R&D")
            
            if G.has_node(rd):
                add_unique_edge(G, pk, rd, "affiliated_with", 
                              layer="micro",  # Add layer attribute
                              first_year=str(first_y) if first_y is not None else "", 
                              last_year=str(last_y) if last_y is not None else "")
                created_aff_with += 1
                
            if G.has_node(firm_key(cid)):
                add_unique_edge(G, pk, firm_key(cid), "member_of", 
                              layer="micro",  # Add layer attribute
                              first_year=str(first_y) if first_y is not None else "", 
                              last_year=str(last_y) if last_y is not None else "")
                created_member_of += 1

    print(f"  -> Attached inventors to R&D/firm: affiliated_with={created_aff_with}, member_of={created_member_of}")

    # 3) Build clique co-inventor edges per publication (always create edges for co-listed inventors)
    total_edges = 0
    intra = 0
    inter = 0
    external_collab = 0
    seen_pairs = set() if MAX_DEDUP_PAIRS else None

    for pub, persons in tqdm(pub_to_persons.items(), desc="  - building co-inventor cliques"):
        ppl = list(persons)
        if len(ppl) < 2:
            continue
        for i in range(len(ppl)):
            for j in range(i + 1, len(ppl)):
                a, b = ppl[i], ppl[j]
                if a == b:
                    continue
                pair = (a, b) if a < b else (b, a)
                if seen_pairs is not None and pair in seen_pairs:
                    continue
                if seen_pairs is not None and len(seen_pairs) < MAX_DEDUP_PAIRS:
                    seen_pairs.add(pair)

                # intra/inter stats using person_company_years (sets)
                ca = set(person_company_years.get(a, {}).keys())
                cb = set(person_company_years.get(b, {}).keys())
                
                # Check if both have roster firm affiliations
                ca_roster = ca & firm_ids_set
                cb_roster = cb & firm_ids_set
                
                if ca_roster & cb_roster:  # Both affiliated with roster firms and share at least one
                    intra += 1
                    edge_type = "intra_company"
                elif ca_roster or cb_roster:  # At least one affiliated with roster firm
                    inter += 1
                    edge_type = "inter_company"
                else:  # Neither affiliated with roster firms
                    external_collab += 1
                    edge_type = "external_collab"

                # CRITICAL: Add layer="micro" to all co-inventor edges
                # Make sure both nodes exist and are properly typed
                if not G.has_node(a):
                    G.add_node(a, type="inventor", layer="micro", name="Unknown")
                if not G.has_node(b):
                    G.add_node(b, type="inventor", layer="micro", name="Unknown")
                
                add_unique_edge(G, a, b, "co_inventor", 
                              layer="micro",  # This is key for visualization
                              source_layer="micro",  # Additional layer markers
                              target_layer="micro",
                              publication=str(pub),
                              collaboration_type=edge_type)
                total_edges += 1

    # debug summary
    created_inventors = sum(1 for n, d in G.nodes(data=True) if d.get("type") == "inventor")
    micro_edges = sum(1 for u, v, d in G.edges(data=True) if d.get("layer") == "micro")
    
    print(f"  -> Created/updated {created_inventors} inventor nodes")
    print(f"  -> Created {total_edges} co_inventor edges:")
    print(f"     - {intra} intra-company collaborations")
    print(f"     - {inter} inter-company collaborations") 
    print(f"     - {external_collab} external collaborations")
    print(f"  -> Total edges with layer='micro': {micro_edges}")
    
    return total_edges

def verify_micro_layer_connections(G):
    """
    Verify that micro layer inventor connections are properly created.
    """
    print("\n=== MICRO LAYER VERIFICATION ===")
    
    # Count inventor nodes
    inventors = [n for n, d in G.nodes(data=True) if d.get("type") == "inventor"]
    print(f"Total inventor nodes: {len(inventors)}")
    
    # Count micro layer edges
    micro_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d.get("layer") == "micro"]
    print(f"Total edges with layer='micro': {len(micro_edges)}")
    
    # Count co_inventor edges specifically
    co_inventor_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d.get("type") == "co_inventor"]
    print(f"Total co_inventor edges: {len(co_inventor_edges)}")
    
    # Count co_inventor edges with micro layer
    micro_co_inventor = [(u, v, d) for u, v, d in G.edges(data=True) 
                        if d.get("type") == "co_inventor" and d.get("layer") == "micro"]
    print(f"Co_inventor edges with layer='micro': {len(micro_co_inventor)}")
    
    # Sample some inventor-to-inventor connections
    inventor_to_inventor = []
    for u, v, d in co_inventor_edges[:10]:  # Sample first 10
        if (G.nodes[u].get("type") == "inventor" and 
            G.nodes[v].get("type") == "inventor"):
            inventor_to_inventor.append((u, v, d))
    
    print(f"\nSample inventor-to-inventor connections:")
    for i, (u, v, d) in enumerate(inventor_to_inventor[:5]):
        print(f"  {i+1}. {u} <-> {v}")
        print(f"     Edge type: {d.get('type')}, Layer: {d.get('layer')}")
        print(f"     Node u: {G.nodes[u]}")
        print(f"     Node v: {G.nodes[v]}")
    
    # Check if inventors have proper layer attributes
    inventors_with_micro_layer = [n for n in inventors if G.nodes[n].get("layer") == "micro"]
    print(f"\nInventors with layer='micro': {len(inventors_with_micro_layer)}")
    
    # Find inventors with the most connections
    inventor_connections = {}
    for u, v, d in co_inventor_edges:
        if G.nodes[u].get("type") == "inventor":
            inventor_connections[u] = inventor_connections.get(u, 0) + 1
        if G.nodes[v].get("type") == "inventor":
            inventor_connections[v] = inventor_connections.get(v, 0) + 1
    
    if inventor_connections:
        top_connected = sorted(inventor_connections.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\nTop connected inventors:")
        for inv, count in top_connected:
            print(f"  {inv}: {count} connections")
            print(f"    Node data: {G.nodes[inv]}")
    
    return {
        'inventors': len(inventors),
        'micro_edges': len(micro_edges),
        'co_inventor_edges': len(co_inventor_edges),
        'micro_co_inventor': len(micro_co_inventor),
        'inventors_with_micro_layer': len(inventors_with_micro_layer)
    }

def clean_graph_for_graphml(G):
    """
    Clean graph attributes to ensure GraphML compatibility.
    Converts lists and other non-serializable types to strings.
    """
    print("Cleaning graph attributes for GraphML export...")
    
    # Clean node attributes
    for node, attrs in G.nodes(data=True):
        for key, value in attrs.items():
            if isinstance(value, (list, tuple, set)):
                attrs[key] = "|".join(map(str, value)) if value else ""
            elif value is None:
                attrs[key] = ""
            elif not isinstance(value, (str, int, float, bool)):
                attrs[key] = str(value)
    
    # Clean edge attributes
    for u, v, key, attrs in G.edges(data=True, keys=True):
        for attr_key, value in attrs.items():
            if isinstance(value, (list, tuple, set)):
                attrs[attr_key] = "|".join(map(str, value)) if value else ""
            elif value is None:
                attrs[attr_key] = ""
            elif not isinstance(value, (str, int, float, bool)):
                attrs[attr_key] = str(value)
    
    print("  -> Graph attributes cleaned for GraphML compatibility")

# ======================================================================
# Main builder
# ======================================================================
def run_network_construction():
    print("--- Starting Graph Builder (revamped inventor/person handling) ---")

    # 1) Load CSVs
    print("[1/9] Loading CSV files from", BASE_PATH)
    df_attr = pd.read_csv(os.path.join(BASE_PATH, "h7_basic_data.csv"), dtype="object", low_memory=False)
    df_macro = pd.read_csv(os.path.join(BASE_PATH, "network_macro_data.csv"), dtype="object", low_memory=False)
    df_supply = pd.read_csv(os.path.join(BASE_PATH, "supply_chain_data.csv"), dtype="object", low_memory=False)
    df_uni_edges = pd.read_csv(os.path.join(BASE_PATH, "firm_university_edges.csv"), dtype="object", low_memory=False)
    df_exec = pd.read_csv(os.path.join(BASE_PATH, "executive_details_enriched.csv"), dtype="object", low_memory=False)
    df_micro = pd.read_csv(os.path.join(BASE_PATH, "network_micro_data.csv"), dtype="object", low_memory=False)
    df_patent = pd.read_csv(os.path.join(BASE_PATH, "master_patent_data.csv"), dtype="object", low_memory=False)
    df_overseas = pd.read_csv(os.path.join(BASE_PATH, "overseas_revenue_data.csv"), dtype="object", low_memory=False)
    df_party = pd.read_csv(os.path.join(BASE_PATH, "party_org_data.csv"), dtype="object", low_memory=False)
    print("  -> Loaded files.")

    # 2) Normalize column names and handle Chinese columns
    print(f"[2/9] Normalizing columns and filtering by year {START_YEAR}-{END_YEAR} ...")
    for df in [df_attr, df_macro, df_supply, df_uni_edges, df_exec, df_micro, df_patent, df_overseas, df_party]:
        # normalization returns df but we don't reassign because it mutates .columns
        normalize_cols(df)

    # map some Chinese column names if present
    col_map_variants = {
        "证券代码": "company_id",
        "统计截止日期": "cutoff_date",
        "年": "year",
        "公开公告号": "publication_number"
    }
    for df in (df_overseas, df_party, df_patent):
        for old, new in col_map_variants.items():
            if old in df.columns:
                df.rename(columns={old: new}, inplace=True)

    def _num(s):
        try:
            return pd.to_numeric(s, errors="coerce")
        except Exception:
            return pd.NA

    # apply year filtering where columns exist
    for df, col in [
        (df_attr, "year"), (df_macro, "year"), (df_supply, "year"),
        (df_uni_edges, "year"), (df_exec, "year"), (df_micro, "year"),
        (df_patent, "patent_year"), (df_party, "year")
    ]:
        if col in df.columns:
            df[col] = _num(df[col])
            # filter rows in-place
            df.query(f"{START_YEAR} <= {col} <= {END_YEAR}", inplace=True)

    # filter overseas by cutoff_date-derived year
    if "cutoff_date" in df_overseas.columns:
        df_overseas["_year"] = pd.to_datetime(df_overseas["cutoff_date"], errors="coerce").dt.year
        df_overseas = df_overseas[(df_overseas["_year"] >= START_YEAR) & (df_overseas["_year"] <= END_YEAR)]

    # latest attributes per firm and roster
    df_attr_latest = df_attr.sort_values("year").drop_duplicates("company_id", keep="last")
    firm_ids = pd.Index(df_attr_latest["company_id"].dropna().astype(str).unique())
    firm_ids_set = set(map(str, firm_ids))
    print(f"  -> Firm roster size (in-window): {len(firm_ids_set)}")

    # 3) Initialize graph
    G = nx.MultiGraph()
    G.add_node(GOV_KEY, type="government", layer="meso", name="Government")

    print("[3/9] Creating central university registry...")
    uni_registry = {}  # name -> canonical_key
    
    # Load the optional translation map to link English and Chinese names
    if os.path.exists(UNIVERSITY_MAP_FILE):
        print("  -> Loading university translation map from file...")
        df_uni_map = normalize_cols(pd.read_csv(UNIVERSITY_MAP_FILE, dtype="object"))
        translation_count = 0
        if {"chinese_name", "english_name"}.issubset(df_uni_map.columns):
            for _, r in df_uni_map.iterrows():
                cn_name = r.get("chinese_name")
                en_name = r.get("english_name")
                if pd.notna(cn_name) and pd.notna(en_name):
                    canonical_key = university_key(cn_name) # Use Chinese name for the key
                    uni_registry[cn_name] = canonical_key
                    uni_registry[en_name] = canonical_key
                    translation_count += 1
        print(f"  -> Applied {translation_count} translations from map file.")

    # Add any remaining universities from the edges file
    if "university_name" in df_uni_edges.columns:
        for uni_name in df_uni_edges["university_name"].dropna().unique():
            if uni_name not in uni_registry:
                uni_registry[uni_name] = university_key(uni_name)
    
    # Ensure all university nodes from the completed registry are created NOW.
    for name, key in uni_registry.items():
        if not G.has_node(key):
            G.add_node(key, type="university", layer="meso", name=name)

    print(f"  -> Registry created with {len(set(uni_registry.values()))} unique universities.")

    # 4) Create firm and department nodes
    print("[3/9] Creating firm and department nodes...")
    for cid in tqdm(firm_ids, desc="  - Firms"):
        G.add_node(firm_key(cid), type="firm", layer="macro", firm_id=cid)
    for cid in tqdm(firm_ids, desc="  - Departments"):
        for lbl in DEPT_LABELS:
            d = dept_key(cid, lbl)
            if not G.has_node(d):
                G.add_node(d, type="department", layer="meso", firm_id=cid, name=lbl)
            add_unique_edge(G, d, firm_key(cid), "part_of")

    # 5) Executives: add exec nodes only for firms in roster, attach to dept
    print("[4/9] Processing executives and attaching to departments...")
    exec_created = 0
    exec_skipped_no_roster = 0
    df_exec = normalize_cols(df_exec)
    if {"company_id", "person_id"}.issubset(df_exec.columns):
        df_exec = df_exec.dropna(subset=["company_id", "person_id"]).copy()
        for _, r in tqdm(df_exec.iterrows(), total=len(df_exec), desc="  - Exec rows"):
            raw_cid = r.get("company_id")
            raw_pid = r.get("person_id")
            if pd.isna(raw_cid) or pd.isna(raw_pid):
                continue
            cid = normalize_cid_raw(raw_cid)
            pid = str(raw_pid).strip()
            if cid not in firm_ids_set:
                exec_skipped_no_roster += 1
                continue
            ekey = exec_key(cid, pid)
            if not G.has_node(ekey):
                G.add_node(ekey, type="executive", layer="micro", firm_id=cid, person_id=pid, position=str(r.get("position","")))
                exec_created += 1
            # attach exec as assigned_to dept if mapping exists
            dept_lbl = map_position_to_department(r.get("position",""))
            if dept_lbl and G.has_node(dept_key(cid, dept_lbl)):
                add_unique_edge(G, ekey, dept_key(cid, dept_lbl), "assigned_to")
            else:
                add_unique_edge(G, ekey, firm_key(cid), "member_of")
    print(f"  -> Execs created: {exec_created}, skipped (no roster): {exec_skipped_no_roster}")

    # 6) Inventor collaborations (person nodes + co_inventor cliques)
    print("[5/9] Creating inventor/person nodes and co-inventor collaborations...")
    pat_map = None
    if {"publication_number", "matched_stock_code"}.issubset(df_patent.columns):
        pat_map = df_patent[["publication_number", "matched_stock_code"]].dropna().copy()
        print(f"  -> Patent mapping available with {len(pat_map)} entries")
    total_coinv = process_inventor_collaborations(G, df_micro, firm_ids_set, pat_map)

    # 7) Company-level edges
    # supply chain
    df_supply = normalize_cols(df_supply)
    source_col = target_col = relation_col = None
    for c in df_supply.columns:
        lc = c.lower()
        if "source" in lc:
            source_col = c
        elif "target" in lc:
            target_col = c
        elif "relation" in lc:
            relation_col = c
            
    if source_col and target_col and relation_col:
        df_sc = df_supply[df_supply[relation_col].str.lower() != "competitor"].drop_duplicates(subset=[source_col, target_col, relation_col])
        print(f"[6/9] Processing {len(df_sc)} supply chain relationships...")
        for _, r in tqdm(df_sc.iterrows(), total=len(df_sc), desc="  - supply chain"):
            a_raw = r.get(source_col)
            b_raw = r.get(target_col)
            if pd.isna(a_raw) or pd.isna(b_raw): continue

            # --- NEW ROBUST LOGIC ---
            # Resolve keys for both partners
            keys_to_connect = []
            for partner_raw in [a_raw, b_raw]:
                partner_key = None
                # 1. Is it a known university?
                if partner_raw in uni_registry:
                    partner_key = uni_registry[partner_raw]
                else:
                    # 2. If not, is it a known firm from the roster?
                    partner_cid = normalize_cid_raw(partner_raw)
                    if partner_cid in firm_ids_set:
                        partner_key = firm_key(partner_cid)
                    else:
                        # 3. If not, it's a new external firm.
                        partner_key = firm_key(partner_cid if partner_cid else slugify(str(partner_raw)))
                        if not G.has_node(partner_key):
                            G.add_node(partner_key, type="firm", layer="macro", 
                                       firm_id=partner_cid, name=str(partner_raw))
                
                if partner_key and G.has_node(partner_key):
                    keys_to_connect.append(partner_key)

            # If both partners were successfully resolved to nodes, add the edge
            if len(keys_to_connect) == 2:
                add_unique_edge(G, keys_to_connect[0], keys_to_connect[1], "supply_chain")

    # party org -> gov
    df_party = normalize_cols(df_party)
    if "company_id" in df_party.columns:
        for cid in tqdm(pd.Index(df_party["company_id"].dropna().astype(str).unique()), desc="  - party org"):
            cidn = normalize_cid_raw(cid)
            if cidn and G.has_node(firm_key(cidn)):
                add_unique_edge(G, firm_key(cidn), GOV_KEY, "gov_affiliation_party")
    # state-owned
    if {"company_id", "equity_nature"}.issubset(df_attr_latest.columns):
        soes = df_attr_latest.loc[df_attr_latest["equity_nature"] == "国企", "company_id"].dropna().astype(str).unique()
        for cid in tqdm(soes, desc="  - SOEs"):
            cidn = normalize_cid_raw(cid)
            if cidn and G.has_node(firm_key(cidn)):
                add_unique_edge(G, firm_key(cidn), GOV_KEY, "state_owned")
    # overseas
    rev_cols = [c for c in ["收入金额（元）", "收入比例(%)", "收入金额(元)"] if c in df_overseas.columns]
    if "company_id" in df_overseas.columns and rev_cols:
        def _has_overseas(grp):
            for c in rev_cols:
                try:
                    nums = pd.to_numeric(grp[c].str.replace("%", "", regex=False), errors="coerce").fillna(0)
                except Exception:
                    nums = pd.to_numeric(grp[c], errors="coerce").fillna(0)
                if (nums > 0).any(): return True
            return False
        for cid, grp in tqdm(df_overseas.groupby("company_id"), desc="  - overseas"):
            cidn = normalize_cid_raw(cid)
            if not cidn: continue
            if _has_overseas(grp) and G.has_node(firm_key(cidn)):
                sub_key = f"subsidiary:{cidn}:overseas"
                if not G.has_node(sub_key):
                    G.add_node(sub_key, type="subsidiary", layer="macro", firm_id=cidn, name=f"Overseas subsidiary of {cidn}")
                add_unique_edge(G, firm_key(cidn), sub_key, "has_subsidiary")

    # 8) Department-level edges (R&D copatent and university links)
    print("[7/9] Department-level edges (R&D copatent, R&D↔university, intra-company)...")
    df_macro = normalize_cols(df_macro)
    # R&D copatent
    src_macro = tgt_macro = None
    for c in df_macro.columns:
        lc = c.lower()
        if "source" in lc and ("stock" in lc or "id" in lc):
            src_macro = c
        elif "target" in lc and ("stock" in lc or "id" in lc):
            tgt_macro = c
    if src_macro and tgt_macro:
        pairs = df_macro[[src_macro, tgt_macro]].dropna().drop_duplicates().values.tolist()
        for cid1, cid2 in tqdm(pairs, desc="  - copatent pairs"):
            cid1n = normalize_cid_raw(cid1); cid2n = normalize_cid_raw(cid2)
            if cid1n and cid2n:
                rd1 = dept_key(cid1n, "R&D"); rd2 = dept_key(cid2n, "R&D")
                if G.has_node(rd1) and G.has_node(rd2):
                    add_unique_edge(G, rd1, rd2, "copatent_collaboration")

    # firm<->university
    df_uni_edges = normalize_cols(df_uni_edges)
    if {"company_id", "university_name"}.issubset(df_uni_edges.columns):
        # University nodes are already created. We just look up their keys and add edges.
        for _, r in tqdm(df_uni_edges.iterrows(), total=len(df_uni_edges), desc="  - firm↔uni rows"):
            cid_raw = r.get("company_id"); uni_name = r.get("university_name")
            if pd.isna(cid_raw) or pd.isna(uni_name): continue
            
            cid = normalize_cid_raw(cid_raw)
            rd_key = dept_key(cid, "R&D")
            uni_key = uni_registry.get(uni_name) # Get canonical key from registry
            
            if uni_key and G.has_node(rd_key) and G.has_node(uni_key):
                add_unique_edge(G, rd_key, uni_key, "research_collaboration")

    # intra-company reporting edges
    for cid in tqdm(firm_ids, desc="  - intra-company dept edges"):
        exec_node = dept_key(cid, "Executive Board / C-Suite")
        for src_lbl in ["Board of Directors", "Board Committee", "Supervisory Board"]:
            s = dept_key(cid, src_lbl)
            if G.has_node(s) and G.has_node(exec_node):
                add_unique_edge(G, s, exec_node, "internal_reporting")
        for dst_lbl in ["Party & Union Organization", "R&D", "Compliance & Governance"]:
            d = dept_key(cid, dst_lbl)
            if G.has_node(exec_node) and G.has_node(d):
                add_unique_edge(G, exec_node, d, "internal_reporting")
        pnode = dept_key(cid, "Party & Union Organization")
        if G.has_node(pnode):
            add_unique_edge(G, pnode, GOV_KEY, "gov_affiliation_party")

    # 9) Micro-layer: same-department exec cliques + exec affiliations to gov & uni (only for roster firms)
    print("[8/9] Micro-layer: exec cliques and exec affiliations ...")
    same_dept_count = 0
    if {"company_id", "person_id", "position"}.issubset(df_exec.columns):
        df_exec["_dept_lbl"] = df_exec["position"].apply(map_position_to_department)
        for (cid, dept_lbl), grp in tqdm(df_exec.groupby(["company_id", "_dept_lbl"]), desc="  - exec groups"):
            if pd.isna(cid) or pd.isna(dept_lbl): continue
            cidn = normalize_cid_raw(cid)
            if cidn not in firm_ids_set: continue
            execs = []
            for _, row in grp.iterrows():
                pid = row.get("person_id")
                if pd.isna(pid): continue
                k = exec_key(cidn, str(pid))
                if G.has_node(k):
                    execs.append(k)
            if len(execs) < 2: continue
            try:
                execs = sorted(execs, key=lambda x: int(x.split(":")[-1]) if x.split(":")[-1].isdigit() else x)
            except Exception:
                execs = sorted(execs)
            if MAX_EXEC_PER_DEPT is not None and len(execs) > MAX_EXEC_PER_DEPT:
                execs = execs[:MAX_EXEC_PER_DEPT]
            for i in range(len(execs)):
                for j in range(i + 1, len(execs)):
                    add_unique_edge(G, execs[i], execs[j], "same_department")
                    same_dept_count += 1
    print(f"  -> same_department exec edges created: {same_dept_count}")

    # exec affiliations (gov_tie_count, affiliated_universities, affiliated_companies/other employments)
    print("[9/9] Adding exec affiliations (gov ties, alumni ties, external seats) ...")
    gov_added = alumni_added = ext_added = 0
    exec_cols = df_exec.columns.tolist()
    gov_col = uni_col = company_col = other_col = None
    for col in exec_cols:
        lc = col.lower()
        if "gov" in lc and ("tie" in lc or "count" in lc):
            gov_col = col
        elif "university" in lc or "universities" in lc:
            uni_col = col
        elif "affiliated" in lc and "companies" in lc:
            company_col = col
        elif "employment" in lc or "other" in lc:
            other_col = col
    print(f"  -> Mapped affiliation columns: gov={gov_col}, uni={uni_col}, company={company_col}, other={other_col}")

    # iterate exec rows; only attach affiliations for exec entries whose company is in roster
    for _, r in tqdm(df_exec.iterrows(), total=len(df_exec), desc="  - exec affiliations"):
        if pd.isna(r.get("company_id")) or pd.isna(r.get("person_id")):
            continue
        cid = normalize_cid_raw(r.get("company_id"))
        pid = str(r.get("person_id"))
        if cid not in firm_ids_set:
            continue
        ekey = exec_key(cid, pid)
        if not G.has_node(ekey):
            G.add_node(ekey, type="executive", layer="micro", firm_id=cid, person_id=pid, position=str(r.get("position","")))
            add_unique_edge(G, ekey, firm_key(cid), "member_of")

        # gov ties
        if gov_col:
            try:
                if pd.to_numeric(r.get(gov_col), errors="coerce") > 0:
                    add_unique_edge(G, ekey, GOV_KEY, "gov_tie")
                    gov_added += 1
            except Exception:
                pass

        # affiliated universities -> alumni_tie
        if uni_col:
            for uni_name in parse_listish(r.get(uni_col)):
                if not uni_name: continue
                # Look up the canonical key from the registry
                uni_key = uni_registry.get(uni_name)
                # Only add an edge if the university is in our known registry
                if uni_key and G.has_node(uni_key):
                    add_unique_edge(G, ekey, uni_key, "alumni_tie")
                    alumni_added += 1

        # external board seats: affiliated_companies + other employments
        ext_cids = []
        if company_col:
            ext_cids += parse_listish(r.get(company_col))
        if other_col:
            ext_cids += parse_listish(r.get(other_col))
        dept_lbl = map_position_to_department(r.get("position",""))
        for ext in set([normalize_cid_raw(x) for x in ext_cids if x and str(x).strip()]):
            if ext and ext in firm_ids_set and G.has_node(dept_key(ext, dept_lbl)):
                add_unique_edge(G, ekey, dept_key(ext, dept_lbl), "external_board_seat")
                ext_added += 1

    print(f"  -> gov_tie edges added: {gov_added}; alumni edges: {alumni_added}; external_board_seat edges: {ext_added}")

    # Final cleanup: remove depts without micro neighbors and isolates
    print("Final cleanup: removing empty departments and isolates...")
    empty_depts = []
    for n, d in G.nodes(data=True):
        if d.get("type") == "department":
            micro_neighbors = [nb for nb in G.neighbors(n) if G.nodes[nb].get("layer") == "micro"]
            if len(micro_neighbors) == 0:
                empty_depts.append(n)
    G.remove_nodes_from(empty_depts)
    print(f"  -> removed {len(empty_depts)} empty department nodes")

    isolated = list(nx.isolates(G))
    G.remove_nodes_from(isolated)
    print(f"  -> removed {len(isolated)} isolated nodes")

    # Clean and save GraphML
    clean_graph_for_graphml(G)  # Add this line
    out_file = os.path.join(BASE_PATH, f"network_{START_YEAR}_{END_YEAR}.graphml")
    nx.write_graphml(G, out_file)

    # Reporting
    node_types = pd.Series({n: d.get("type") for n, d in G.nodes(data=True)}).value_counts()
    etypes = []
    for u, v, k, data in G.edges(keys=True, data=True):
        etypes.append(data.get("type", "(none)"))
    edge_types = pd.Series(etypes).value_counts()

    print("\n--- Graph Construction Complete ---")
    print(f"Graph saved to: {out_file}")
    print(f"Nodes: {G.number_of_nodes()}, Edges (multi counted): {G.number_of_edges()}")
    print("\nNode counts:\n", node_types)
    print("\nEdge counts:\n", edge_types)

    # Inventor diagnostics
    person_count = len([n for n, d in G.nodes(data=True) if d.get("type") == "person"])
    inventor_edges = edge_types.get("co_inventor", 0)
    exec_nodes = len([n for n, d in G.nodes(data=True) if d.get("type") == "executive"])
    uni_nodes = len([n for n, d in G.nodes(data=True) if d.get("type") == "university"])

    print("\n--- Detailed Inventor/Person Analysis ---")
    print(f"Person nodes: {person_count}")
    print(f"Co-inventor edges: {inventor_edges}")
    print(f"Executive nodes: {exec_nodes}")
    print(f"University nodes: {uni_nodes}")

    return G

# ======================================================================
# Optional analysis helper
# ======================================================================
def analyze_inventor_networks(G):
    """Fixed to look for 'inventor' nodes instead of 'person' nodes"""
    print("\n=== INVENTOR NETWORK ANALYSIS ===")
    
    # Look for 'inventor' nodes, not 'person' nodes
    inventors = [n for n, d in G.nodes(data=True) if d.get("type") == "inventor"]
    print(f"Total inventors: {len(inventors)}")
    
    # Count different types of co-inventor collaborations
    intra = inter = external = 0
    co_inventor_edges = []
    
    for u, v, data in G.edges(data=True):
        if data.get("type") == "co_inventor":
            co_inventor_edges.append((u, v, data))
            collab_type = data.get("collaboration_type", "unknown")
            if collab_type == "intra_company":
                intra += 1
            elif collab_type == "inter_company":
                inter += 1
            elif collab_type == "external_collab":
                external += 1
    
    print(f"Total co-inventor edges: {len(co_inventor_edges)}")
    print(f"Intra-company collaborations: {intra}")
    print(f"Inter-company collaborations: {inter}")
    print(f"External collaborations: {external}")
    
    # Verify micro layer attributes
    micro_layer_inventors = [n for n in inventors if G.nodes[n].get("layer") == "micro"]
    micro_layer_edges = [e for e in co_inventor_edges if e[2].get("layer") == "micro"]
    
    print(f"Inventors with layer='micro': {len(micro_layer_inventors)}")
    print(f"Co-inventor edges with layer='micro': {len(micro_layer_edges)}")
    
    return {
        'total_inventors': len(inventors),
        'co_inventor_edges': len(co_inventor_edges),
        'intra_company': intra,
        'inter_company': inter,
        'external_collab': external,
        'micro_layer_inventors': len(micro_layer_inventors),
        'micro_layer_edges': len(micro_layer_edges)
    }

# ======================================================================
# Run
# ======================================================================
if __name__ == "__main__":
    G = run_network_construction()
    
    # Add these lines for verification
    verify_micro_layer_connections(G)
    analyze_inventor_networks(G)  # Use the fixed version
