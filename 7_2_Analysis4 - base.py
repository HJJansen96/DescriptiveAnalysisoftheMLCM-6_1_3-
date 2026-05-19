import pandas as pd
import networkx as nx
import numpy as np
import os
import matplotlib.pyplot as plt
import pickle
import random
import sys
import platform
import traceback
import importlib.metadata
from tqdm import tqdm 
import time

# --- CONFIGURATION & CONSTANTS ---

# Realistic IPC-like Categories for the Vector Space
IPC_CATEGORIES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
NUM_CATEGORIES = len(IPC_CATEGORIES)

# --- HELPER FUNCTIONS ---

def logit(z):
    """Standard Logit Function with overflow protection."""
    return 1 / (1 + np.exp(-np.clip(z, -20, 20)))

class KnowledgeVector:
    """
    Represents knowledge as a vector of proficiency levels (0.0 to 1.0).
    """
    def __init__(self, vector=None):
        if vector is not None:
            self.vector = np.array(vector, dtype=float)
        else:
            self.vector = np.zeros(NUM_CATEGORIES)

    @staticmethod
    def from_string_list(kene_list):
        """Converts legacy string kenes (from CSV) into a vector profile."""
        v = np.zeros(NUM_CATEGORIES)
        if not isinstance(kene_list, list):
            if isinstance(kene_list, str) and kene_list.lower() != 'nan':
                kene_list = kene_list.split(';')
            else:
                return KnowledgeVector(v)
        
        for k in kene_list:
            if isinstance(k, str) and k != 'nan':
                idx = hash(k) % NUM_CATEGORIES
                v[idx] += 0.15 # Stronger initial endowment
        
        v = np.clip(v, 0, 1.0)
        return KnowledgeVector(v)

    @staticmethod
    def random_init():
        # Initialize with a "Spiky" profile (Specialist)
        v = np.random.dirichlet(np.ones(NUM_CATEGORIES), size=1)[0] * 4.0 
        v = np.clip(v, 0, 1.0)
        return KnowledgeVector(v)

    def distance(self, other):
        """Calculates Euclidean distance (Cognitive Distance)."""
        return np.linalg.norm(self.vector - other.vector) / np.sqrt(NUM_CATEGORIES)

    def combine(self, other, rate=0.1):
        """Learns from another vector (Absorptive Capacity)."""
        diff = np.maximum(other.vector - self.vector, 0)
        self.vector += diff * rate
        self.vector = np.clip(self.vector, 0, 1.0)

    def dynamic_decay(self, base_rate):
        """
        Entropy scales with Total Knowledge (Complexity Cost).
        Prevents 'Master of Everything'.
        """
        total_knowledge = np.sum(self.vector)
        # Quadratic penalty to force specialization
        penalty_factor = 1.0 + (total_knowledge * 0.35) ** 2 
        effective_rate = base_rate * penalty_factor
        self.vector *= (1.0 - effective_rate)

# --- ENVIRONMENT AGENTS ---

class MarketEnvironment:
    """
    Simulates Economic Pull and Deterministic Shocks.
    """
    def __init__(self, turbulence=False):
        self.demand_vector = KnowledgeVector.random_init()
        self.liquidity = 1.0
        self.cycle_timer = 0
        self.turbulence = turbulence 
        # Define the exact moments for the shocks
        self.shock_schedule = [125, 250, 375]

    def step(self, current_step):
        # 1. Slow Drift (Always happens)
        drift = np.random.normal(0, 0.01, NUM_CATEGORIES)
        self.demand_vector.vector = np.clip(self.demand_vector.vector + drift, 0, 1)

        # 2. Economic Cycles (Sine Wave)
        self.cycle_timer += 1
        self.liquidity = 1.0 + 0.25 * np.sin(self.cycle_timer / 20.0)

        # 3. Deterministic Shocks (The "Well-Defined" Events)
        if self.turbulence and current_step in self.shock_schedule:
            print(f"   >>> ⚠️ MARKET SHOCK TRIGGERED AT STEP {current_step} <<<")
            
            # Reduce Liquidity (Crash)
            self.liquidity = 0.5 
            
            # Drastic shift in Demand Vector (The "Paradigm Shift")
            shift = np.random.uniform(-0.8, 0.8, NUM_CATEGORIES)
            self.demand_vector.vector = np.clip(self.demand_vector.vector + shift, 0, 1)

    # --- ADDED METHOD BELOW ---
    def get_market_fit(self, firm_kene_vector):
        """
        Calculates how well a firm's knowledge matches market demand.
        Returns a value between 0.0 (no fit) and 1.0 (perfect fit).
        """
        # Calculate cognitive distance
        dist = self.demand_vector.distance(firm_kene_vector)
        
        # Market fit is the inverse of distance. 
        # If distance is 0 (perfect match), fit is 1.0.
        return np.clip(1.0 - dist, 0.0, 1.0)

class GovernmentAgent:
    """
    Dynamic Policy Agent.
    """
    def __init__(self, model):
        self.model = model
        self.subsidy_level = 1.0
        
    def step(self):
        if self.model.scenario == 'subsidy_h6':
            # Check system health
            total_patents = self.model.total_internal_patents + self.model.total_co_patents
            # If innovation lags behind time (proxy for stagnation)
            if total_patents < (self.model.steps * 2):
                self.subsidy_level = 2.0 # Trigger Stimulus
            else:
                self.subsidy_level = 1.0 

    def get_subsidy_multiplier(self, firm):
        if self.model.scenario == 'subsidy_h6':
            if firm.ownership == 'SOE':
                return self.subsidy_level * 1.5 
            else:
                return self.subsidy_level
        return 1.0

# --- SIMULATION AGENTS ---

class PersonAgent(object): 
    """Micro Agent."""
    def __init__(self, unique_id, model, firm_id, dept_id, mobility_prob=0.01):
        self.unique_id = unique_id
        self.model = model
        self.firm_id = firm_id
        self.dept_id = dept_id
        self.mobility_prob = mobility_prob
        self.knowledge = KnowledgeVector.random_init()

    def step(self):
        if self.firm_id in self.model.firms:
            firm = self.model.firms[self.firm_id]
            self.knowledge.combine(firm.kene_base, rate=0.05)
            self.knowledge.dynamic_decay(0.005) 
        self.move_firm()

    def move_firm(self):
        if random.random() < self.mobility_prob:
            possible_firms = list(self.model.firms.keys())
            if not possible_firms: return
            new_firm_id = random.choice(possible_firms)
            if new_firm_id == self.firm_id: return
            
            old_firm_id = self.firm_id
            if old_firm_id in self.model.firms:
                self.model.firms[old_firm_id].remove_employee(self)

            self.firm_id = new_firm_id
            dept_suffix = self.dept_id.split('_')[-1] if '_' in self.dept_id else 'exec'
            self.dept_id = f"{new_firm_id}_{dept_suffix}"

            if new_firm_id in self.model.firms:
                self.model.firms[new_firm_id].add_employee(self)
            
            # Create Guanxi Tie (H4)
            if old_firm_id in self.model.firms and new_firm_id in self.model.firms:
                self.model.G_macro_trust.add_edge(old_firm_id, new_firm_id, type='guanxi')
            
            self.model.trust_network_dirty = True 

class UniversityAgent(object):
    """Meso Anchor."""
    def __init__(self, unique_id, model, specialization_idx):
        self.unique_id = unique_id
        self.model = model
        v = np.zeros(NUM_CATEGORIES)
        v[specialization_idx] = 1.0 
        v[(specialization_idx + 1) % NUM_CATEGORIES] = 0.9
        self.kene_base = KnowledgeVector(v)

class DepartmentAgent(object): 
    """Meso Functional Unit."""
    def __init__(self, unique_id, model, firm_id, dept_type):
        self.unique_id = unique_id
        self.model = model
        self.firm_id = firm_id
        self.dept_type = dept_type 
        self.buffer_knowledge = KnowledgeVector() 
        self.employees = []

    def dept_step(self):
        if self.firm_id not in self.model.firms: return
        firm = self.model.firms[self.firm_id]
        
        if firm.resources <= 0: return # Zombie check

        for person in self.employees:
            if random.random() < 0.05: 
                self.buffer_knowledge.combine(person.knowledge, rate=0.01)

        if self.dept_type == 'sales':
            market_fit = self.model.market.get_market_fit(firm.kene_base)
            liquidity = self.model.market.liquidity
            
            # Overhead
            sales_cost = firm.size * 0.005 
            firm.resources -= sales_cost
            
            # Revenue Calculation (Linear Scaling)
            if market_fit > 0.5: 
                revenue = (market_fit * liquidity * 5.0) + (firm.size * 0.02 * market_fit)
                firm.resources += revenue

            # Market Pull Learning
            if market_fit > 0.8:
                self.buffer_knowledge.combine(self.model.market.demand_vector, rate=0.05)

        elif self.dept_type == 'rd':
            if 'sales' in firm.departments:
                sales_know = firm.departments['sales'].buffer_knowledge
                firm.kene_base.combine(sales_know, rate=firm.absorptive_capacity)
            
            # University Access
            if firm.resources > 1.0 and random.random() < 0.05:
                if not self.model.universities: return
                uni = random.choice(list(self.model.universities.values()))
                
                firm.resources -= 1.0
                
                dist = firm.kene_base.distance(uni.kene_base)
                subsidy_mult = self.model.gov.get_subsidy_multiplier(firm)
                
                if random.random() < (0.15 * (1-dist) * subsidy_mult):
                    firm.kene_base.combine(uni.kene_base, rate=0.1)
                    firm.uni_wins += 1

class FirmAgent(object): 
    """Macro Agent (The Firm)."""
    def __init__(self, unique_id, model, size, rd_intensity, ownership, initial_kene_base):
        self.unique_id = unique_id
        self.model = model
        self.size = size 
        self.rd_intensity = rd_intensity
        self.ownership = ownership
        
        self.kene_base = KnowledgeVector.from_string_list(initial_kene_base)
        self.absorptive_capacity = np.clip(rd_intensity / 100.0, 0.1, 1.0)
        self.patents_count = 0
        self.resources = size * 1.5 # Initial Endowment
        
        self.departments = {}
        self.employees = [] 

    def add_employee(self, person):
        self.employees.append(person)
        dept_type = 'exec'
        if '_rd' in person.dept_id: dept_type = 'rd'
        elif '_sales' in person.dept_id: dept_type = 'sales'
        elif '_mfg' in person.dept_id: dept_type = 'mfg'
        
        if dept_type in self.departments:
            self.departments[dept_type].employees.append(person)
        else:
             if 'exec' in self.departments: self.departments['exec'].employees.append(person)
             
        if len(self.employees) > 0:
            avg_emp_know = np.mean([p.knowledge.vector for p in self.employees], axis=0)
            res_factor = np.clip(self.resources / (self.size + 1), 0.5, 1.5)
            self.absorptive_capacity = np.mean(avg_emp_know) * res_factor

    def remove_employee(self, person):
        if person in self.employees:
            self.employees.remove(person)
        for dept in self.departments.values():
            if person in dept.employees:
                dept.employees.remove(person)

    def do_internal_rd(self):
        if self.resources <= 0: return 
        
        cost = self.size * (self.rd_intensity / 100.0) * 0.02 
        if self.resources < cost: return 
        self.resources -= cost
        
        growth_rate = self.rd_intensity / 400.0
        if self.model.scenario == "subsidy_h6" and self.ownership == 'SOE':
            growth_rate *= 2.0

        market_multiplier = self.model.market.get_market_fit(self.kene_base) + 0.5
        growth_rate *= market_multiplier

        improvement = np.random.uniform(0, growth_rate, NUM_CATEGORIES)
        self.kene_base.vector = np.clip(self.kene_base.vector + improvement, 0, 1)

        innovation_potential = np.sum(self.kene_base.vector)
        if random.random() < (innovation_potential * self.model.base_patent_prob * market_multiplier):
            self.model.internal_patents_created_this_step += 1
            self.patents_count += 1
            self.resources += 8.0 # Patent Reward
            
    def update_size_and_capacity(self):
        """Evolutionary Dynamics (Turnaround Logic)."""
        if self.resources <= 0: 
            self.resources = 0 
            return 

        network_cost = self.model.G_collab.degree(self.unique_id) * 0.05
        overhead = self.size * 0.005 
        
        total_cost = network_cost + overhead
        self.resources -= total_cost
        
        # Growth
        if self.resources > (self.size * 2.0):
            self.size *= 1.05 
        # Shrinkage (Turnaround)
        elif self.resources < (self.size * 0.2):
            self.size *= 0.95 
            
            # Shed worst ties
            if self.model.G_collab.degree(self.unique_id) > 0:
                partners = list(self.model.G_collab.neighbors(self.unique_id))
                worst_partner = None
                max_dist = -1.0
                for pid in partners:
                    p_agent = self.model.firms[pid]
                    dist = self.kene_base.distance(p_agent.kene_base)
                    if dist > max_dist:
                        max_dist = dist
                        worst_partner = pid
                if worst_partner:
                    self.model.G_collab.remove_edge(self.unique_id, worst_partner)
            
            # Focus Core
            weak_indices = self.kene_base.vector < 0.3
            self.kene_base.vector[weak_indices] = 0.0
            self.kene_base.vector *= 1.1 
            self.kene_base.vector = np.clip(self.kene_base.vector, 0, 1.0)

    def forget_knowledge(self):
        self.kene_base.dynamic_decay(self.model.knowledge_decay_prob)

    def perform_knowledge_transfer(self):
        if self.resources <= 0: return
        if not self.model.G_collab.has_node(self.unique_id): return
        
        partners = list(self.model.G_collab.neighbors(self.unique_id))
        for partner_id in partners:
            if partner_id not in self.model.firms: continue 
            partner = self.model.firms[partner_id]
            
            if self.resources < 0.05: break
            self.resources -= 0.05
            
            tech_dist = self.kene_base.distance(partner.kene_base)
            acap_mult = 4.0 if (self.model.scenario == "subsidy_h6" and self.ownership == 'SOE') else 1.0

            raw_efficiency = 1.0 - tech_dist
            
            # Strategy Physics
            if self.model.scenario_name.startswith('H2: Progressive'):
                acap_efficiency = raw_efficiency ** 1.5 
                if random.random() < 0.05: acap_efficiency = 1.0 
            else:
                acap_efficiency = raw_efficiency ** 2
            
            learn_rate = 0.1 * acap_efficiency * acap_mult
            self.kene_base.combine(partner.kene_base, rate=learn_rate)
            
            # Novelty Logic
            novelty_factor = 0
            if tech_dist < 0.1:
                novelty_factor = 0.0 
            elif self.model.scenario_name.startswith('H2: Progressive'):
                novelty_factor = (tech_dist - 0.3) * 2.5 
            else:
                if tech_dist <= 0.6: novelty_factor = 1.0 - ((tech_dist - 0.4) * 2.0)
                else: novelty_factor = 0.5 - ((tech_dist - 0.6) * 1.5)
            
            novelty_factor = np.clip(novelty_factor, 0, 1)
            
            base_prob = (self.absorptive_capacity + partner.absorptive_capacity) * 2.0
            if random.random() < (base_prob * novelty_factor * self.model.base_patent_prob):
                self.model.co_patents_created_this_step += 1
                self.resources += 4.0
                partner.resources += 4.0

    def calculate_partnership_prob(self, potential_partner):
        current_partners = self.model.G_collab.degree(self.unique_id)
        max_partners = int(10 + np.log1p(self.size) * 5)
        if current_partners >= max_partners: return 0.0

        tech_dist = self.kene_base.distance(potential_partner.kene_base)
        strat_dist = abs(self.rd_intensity - potential_partner.rd_intensity) / 100.0 
        geog_dist = self.model.get_geog_dist(self, potential_partner)
        has_trust_tie = self.model.G_macro_trust.has_edge(self.unique_id, potential_partner.unique_id)
        
        tech_effect = -2.0 * tech_dist 
        if self.model.scenario_name.startswith('H2: Conservative'): tech_effect = -3.0 * tech_dist
        elif self.model.scenario_name.startswith('H2: Progressive'): tech_effect = 1.0 * tech_dist 

        z = self.model.B_INTERCEPT + tech_effect + \
            (self.model.B_STRAT_DIST * strat_dist) + \
            (self.model.B_GEOG_DIST * geog_dist) + \
            (self.model.B_TRUST_TIE * (1 if has_trust_tie else 0))
        
        return logit(z)

    def seek_partners(self):
        if self.resources < 0.2: return
        self.resources -= 0.2
        
        sample_size = 20 if self.ownership == 'SOE' else 40
        all_firm_ids = list(self.model.firms.keys())
        candidates = random.sample(all_firm_ids, min(len(all_firm_ids), sample_size))
        
        for pid in candidates:
            if pid == self.unique_id: continue
            if self.model.G_collab.has_edge(self.unique_id, pid): continue
            partner = self.model.firms[pid]
            prob = self.calculate_partnership_prob(partner)
            if random.random() < prob:
                self.model.G_collab.add_edge(self.unique_id, pid, type="collaboration", formed_at=self.model.steps)

    def firm_step(self):
        self.uni_wins = 0
        self.patents_this_step = 0
        for dept in self.departments.values():
            dept.dept_step()
        self.update_size_and_capacity()
        self.forget_knowledge() 
        self.do_internal_rd()
        self.perform_knowledge_transfer() 
        self.seek_partners()    

class MLCMModel(object):
    def __init__(self, firm_data, person_data, trust_network, geog_dist_matrix, config={}):
        self.steps = 0
        self.G_trust = trust_network
        self.G_collab = nx.Graph()
        self.geog_dist_matrix = geog_dist_matrix 
        self.trust_network_dirty = True 
        
        self.scenario = config.get('scenario', 'baseline') 
        self.scenario_name = config.get('name', 'Baseline') 
        
        # CHECK TURBULENCE FLAG (Config OR Scenario Name)
        is_turbulence = config.get('enable_turbulence', False) or (self.scenario == 'turbulence')
        self.market = MarketEnvironment(turbulence=is_turbulence)

        self.base_patent_prob = config.get('base_patent_prob', 0.05)
        self.B_INTERCEPT = config.get('b_intercept', -0.5)    
        self.B_GEOG_DIST = config.get('b_geog_dist', -0.0001)  
        self.B_STRAT_DIST = config.get('b_strat_dist', -0.817) 
        self.B_TRUST_TIE = config.get('b_trust_tie', 2.0)
        self.knowledge_decay_prob = 0.01
        self.mobility_prob = 0.02

        self.firms = {}
        self.departments = {}
        self.persons = {}
        self.universities = {} 
        self.persons_by_firm = {}
        
        for i in range(8): 
            u_id = f"Uni_{i}"
            self.universities[u_id] = UniversityAgent(u_id, self, i)

        print("  -> Initializing Firms...")
        for _, row in tqdm(firm_data.iterrows(), total=len(firm_data), desc="  - Creating Firms"):
            firm_id = row['firm_id']
            kene_raw = row['kene_base']
            firm = FirmAgent(
                unique_id=firm_id, model=self, size=row['size'],
                rd_intensity=row['rd_intensity'], ownership=row['ownership'],
                initial_kene_base=kene_raw
            )
            self.firms[firm_id] = firm
            self.G_collab.add_node(firm.unique_id) 
            self.persons_by_firm[firm_id] = []
            for dtype in ['rd', 'sales', 'mfg', 'exec']:
                dept_id = f"{firm_id}_{dtype}"
                dept = DepartmentAgent(dept_id, self, firm_id, dtype)
                firm.departments[dtype] = dept
                self.departments[dept_id] = dept

        self.person_to_firm_map = {} 
        print("  -> Initializing People...")
        for _, row in tqdm(person_data.iterrows(), total=len(person_data), desc="  - Creating Persons"):
            person_id = row['person_id']
            firm_id = row['firm_id']
            if firm_id not in self.firms: continue 
            raw_dept = row['dept_type']
            if 'rd' in str(raw_dept): dept_type = 'rd'
            elif 'sales' in str(raw_dept): dept_type = 'sales'
            elif 'prod' in str(raw_dept) or 'mfg' in str(raw_dept): dept_type = 'mfg'
            else: dept_type = 'exec'
            dept_id = f"{firm_id}_{dept_type}"
            person = PersonAgent(person_id, self, firm_id, dept_id, self.mobility_prob)
            self.persons[person_id] = person
            self.person_to_firm_map[person_id] = firm_id
            self.persons_by_firm[firm_id].append(person_id)
            self.firms[firm_id].add_employee(person) 

        self.gov = GovernmentAgent(self)
        self.G_macro_trust = nx.Graph()
        self.rebuild_macro_trust_network()
        self.datacollector_data = []
        self.total_internal_patents = 0 
        self.total_co_patents = 0       
        self.internal_patents_created_this_step = 0
        self.co_patents_created_this_step = 0
        self.collect_data()

    def rebuild_macro_trust_network(self):
        self.G_macro_trust.clear() 
        self.person_to_firm_map = {p.unique_id: p.firm_id for p in self.persons.values()}
        edges = list(self.G_trust.edges())
        if len(edges) > 0:
            for p1, p2 in edges:
                f1 = self.person_to_firm_map.get(p1)
                f2 = self.person_to_firm_map.get(p2)
                if f1 and f2 and f1 != f2:
                    if f1 in self.firms and f2 in self.firms:
                        self.G_macro_trust.add_edge(f1, f2)
        self.trust_network_dirty = False 

    def get_geog_dist(self, firm1, firm2):
        if self.geog_dist_matrix and firm1.unique_id in self.geog_dist_matrix:
             return self.geog_dist_matrix[firm1.unique_id].get(firm2.unique_id, 1000)
        return 1000

    def collect_data(self):
        avg_kene_sum = np.mean([np.sum(f.kene_base.vector) for f in self.firms.values()])
        avg_resources = np.mean([f.resources for f in self.firms.values()])
        model_data = {
            "Step": self.steps,
            "TotalCollaborations": self.G_collab.number_of_edges(),
            "InternalPatents_step": self.internal_patents_created_this_step,
            "CoPatents_step": self.co_patents_created_this_step,
            "TotalPatents_cum": self.total_internal_patents + self.total_co_patents,
            "AvgKnowledgeLevel": avg_kene_sum,
            "AvgFirmResources": avg_resources,
            "MarketLiquidity": self.market.liquidity 
        }
        self.datacollector_data.append(model_data)

    def decay_collaborations(self):
        edges_to_remove = []
        for u, v, data in self.G_collab.edges(data=True):
            if data.get('formed_at', -1) < self.steps:
                if random.random() < 0.2: 
                    edges_to_remove.append((u, v))
        self.G_collab.remove_edges_from(edges_to_remove)

    def step(self):
        self.steps += 1
        self.internal_patents_created_this_step = 0
        self.co_patents_created_this_step = 0
        
        self.decay_collaborations()
        self.gov.step()
        
        # --- CHANGE HERE: Pass self.steps to the market ---
        self.market.step(self.steps) 
        # --------------------------------------------------
        
        person_list = list(self.persons.values())
        random.shuffle(person_list)
        for person in person_list:
            person.step()
            
        if self.trust_network_dirty:
            self.rebuild_macro_trust_network() 
            
        firm_list = list(self.firms.values())
        random.shuffle(firm_list)
        for firm in firm_list:
            firm.firm_step()
            
        self.total_internal_patents += self.internal_patents_created_this_step
        self.total_co_patents += self.co_patents_created_this_step
        self.collect_data()

def print_diagnostic_info(e):
    """Prints error details if the simulation crashes."""
    print("!!! SIMULATION CRASHED !!!")
    print(f"Error: {e}")
    traceback.print_exc()

import warnings
# Silence the pandas/numpy swapaxes warning
warnings.simplefilter(action='ignore', category=FutureWarning)

def corrected_rebuild_macro_trust_network(self):
    """
    Corrected version that aggregates PERSON trust into FIRM trust.
    Fixes the 'Social Capital = 0' bug.
    """
    self.G_macro_trust.clear() 
    # Ensure map uses String IDs to match Graph
    self.person_to_firm_map = {str(p.unique_id): str(p.firm_id) for p in self.persons.values()}
    
    # Dictionary to hold list of trust values for each firm pair
    firm_connections = {}

    # Iterate over the Person Graph (self.G_trust)
    # We assume G_trust nodes are already strings (enforced in main block)
    for u, v, data in self.G_trust.edges(data=True):
        f1 = self.person_to_firm_map.get(u)
        f2 = self.person_to_firm_map.get(v)
        
        if f1 and f2 and f1 != f2:
            if f1 in self.firms and f2 in self.firms:
                # Extract trust value (default to 1.0 if simple link)
                val = data.get('trust', data.get('weight', 1.0))
                
                # Sort to ensure (A,B) and (B,A) are treated as same link
                key = tuple(sorted((f1, f2)))
                if key not in firm_connections:
                    firm_connections[key] = []
                firm_connections[key].append(val)
    
    # Build the Firm Graph with Averaged Values
    for (f1, f2), values in firm_connections.items():
        avg_trust = np.mean(values)
        # ADD THE ATTRIBUTE (Fixes the bug)
        self.G_macro_trust.add_edge(f1, f2, trust=avg_trust)

    self.trust_network_dirty = False

# --- MONKEY PATCH 2: "HIRING SPREE" HEADHUNTER ---
def run_labor_market(model):
    active_firms = [f for f in model.firms.values() if f.resources > 0]
    if len(active_firms) < 10: return

    # 1. OPTIMIZED LIST REBUILD
    for f in active_firms: f.employees = []
    people_source = getattr(model, 'persons', [])
    if isinstance(people_source, dict): people_source = people_source.values()
    
    for p in people_source:
        fid = str(p.firm_id)
        if fid in model.firms: model.firms[fid].employees.append(p)
        elif fid.isdigit() and int(fid) in model.firms: model.firms[int(fid)].employees.append(p)

    # 2. SORT BY WEALTH
    active_firms.sort(key=lambda x: x.resources, reverse=True)
    
    # TITANS: Top 5% (The Super Rich) - They get to hire 3x
    titans = active_firms[:len(active_firms)//20]
    
    # NORMAL RICH: Next 15%
    rich = active_firms[len(active_firms)//20 : len(active_firms)//5]
    
    # POOR: Bottom 50%
    bottom_tier = active_firms[-(len(active_firms)//2):]

    # HELPER: POACH FUNCTION
    def poach(target_pool, source_firm, intensity=0.20):
        employees = getattr(source_firm, 'employees', [])
        # SAFEGUARD LOWERED TO 3 (Max Liquidity)
        if len(employees) <= 3: return
        
        # Success Immunity
        if getattr(source_firm, 'patents_this_step', 0) > 0: return

        count = max(1, int(len(employees) * intensity))
        if len(employees) - count < 3: count = len(employees) - 3
        if count <= 0: return

        for _ in range(count):
            best_worker = max(employees, key=lambda p: np.sum(p.knowledge.vector))
            
            # Pick a rich destination
            dest = random.choice(target_pool)
            if not hasattr(dest, 'employees'): dest.employees = []
            
            employees.remove(best_worker)
            dest.employees.append(best_worker)
            best_worker.firm_id = dest.unique_id

    # 3. EXECUTE HIRING
    for poor_firm in bottom_tier:
        # A. Hiring Spree for Titans (3 rounds)
        # They take 20% + 20% + 20% -> Massive Draining
        for _ in range(3):
            poach(titans, poor_firm, intensity=0.20)
        
        # B. Normal Hiring for Rich (1 round)
        poach(rich, poor_firm, intensity=0.10)

# --- SAVE FUNCTION ---
def safe_save_csv(df, filename):
    max_retries = 5
    for i in range(max_retries):
        try:
            df.to_csv(filename, index=False)
            print(f"✅ Saved {filename}")
            return
        except Exception as e:
            time.sleep(2)
    timestamp = int(time.time())
    try:
        df.to_csv(filename.replace(".csv", f"_BACKUP_{timestamp}.csv"), index=False)
    except:
        pass

# --- 1. INTERNAL R&D (Food Chain + Chapter 11) ---
def improved_do_internal_rd(self):
    self.patents_this_step = 0
    wages = self.size * 0.3
    self.resources -= wages

    # CHAPTER 11: SERIES A RESTART
    if self.resources < -5.0:
        employees = getattr(self, 'employees', [])
        if len(employees) > 5:
            employees.sort(key=lambda p: np.sum(p.knowledge.vector), reverse=True)
            self.employees = employees[:5]
        self.resources = 20.0 
        return

    if self.resources <= 0: return

    strat_name = getattr(self.model, 'config', {}).get('name', '').lower()
    is_soe = (self.ownership == 'SOE')
    cost_multiplier = 1.0; prob_multiplier = 1.0
    is_subsidized = False

    if 'progressive' in strat_name and not 'subsidy' in strat_name:
        cost_multiplier = 1.5; prob_multiplier = 2.0 
    elif 'conservative' in strat_name:
        cost_multiplier = 0.5; prob_multiplier = 0.5 
    elif 'subsidy' in strat_name:
        current_fit = 0.5
        if hasattr(self.model, 'market'): current_fit = self.model.market.get_market_fit(self.kene_base)
        if is_soe and current_fit > 0.5:
            is_subsidized = True; cost_multiplier = 0.0; prob_multiplier = 2.0 
            if self.model.config.get('enable_turbulence', False) or self.resources < 50:
                self.resources += 50.0 
            else: self.resources += 5.0 
        else:
            cost_multiplier = 1.5; prob_multiplier = 2.0 

    base_cost = self.size * (self.rd_intensity / 100.0) * 0.05
    final_cost = base_cost * cost_multiplier
    
    if self.resources < final_cost:
        if prob_multiplier > 1.0: self.resources -= final_cost 
        else: return 
    else: self.resources -= final_cost

    employees = getattr(self, 'employees', [])
    if employees: avg_knowledge = np.mean([np.sum(p.knowledge.vector) for p in employees])
    else: avg_knowledge = 4.0 
    
    competence_boost = (avg_knowledge / 4.0) ** 2.0
    growth_rate = (self.rd_intensity / 400.0)
    improvement = np.random.uniform(0, growth_rate, NUM_CATEGORIES)
    self.kene_base.vector = np.clip(self.kene_base.vector + improvement, 0, 1)
    if employees:
        for p in employees: p.knowledge.vector = np.clip(p.knowledge.vector + improvement, 0, 1)

    innovation_potential = np.sum(self.kene_base.vector)
    mkt_mult = 1.0
    if hasattr(self.model, 'market'): mkt_mult = self.model.market.get_market_fit(self.kene_base) + 0.5
    
    prob = innovation_potential * self.model.base_patent_prob * mkt_mult * prob_multiplier * competence_boost
    
    if random.random() < prob:
        if hasattr(self.model, 'internal_patents_created_this_step'): self.model.internal_patents_created_this_step += 1
        self.patents_count += 1
        self.patents_this_step = 1 
        reward = 25.0 * (1.5 if is_subsidized else 1.0)
        self.resources += reward

# --- 2. UNIVERSITY R&D (Cheaper Entry: 0.5) ---
def improved_dept_step(self):
    if self.firm_id not in self.model.firms: return
    firm = self.model.firms[self.firm_id]
    if firm.resources <= 0: return 

    # Knowledge Mixing (Standard)
    for person in self.employees:
        if random.random() < 0.05: 
            self.buffer_knowledge.combine(person.knowledge, rate=0.01)

    if self.dept_type == 'sales':
        market_fit = self.model.market.get_market_fit(firm.kene_base)
        liquidity = self.model.market.liquidity
        sales_cost = firm.size * 0.005 
        firm.resources -= sales_cost
        if market_fit > 0.5: 
            revenue = (market_fit * liquidity * 5.0) + (firm.size * 0.02 * market_fit)
            firm.resources += revenue
        if market_fit > 0.8:
            self.buffer_knowledge.combine(self.model.market.demand_vector, rate=0.05)

    elif self.dept_type == 'rd':
        if 'sales' in firm.departments:
            sales_know = firm.departments['sales'].buffer_knowledge
            firm.kene_base.combine(sales_know, rate=firm.absorptive_capacity)
        
        # --- CHANGE: COST LOWERED TO 0.5 ---
        # Makes it a viable gamble for smaller firms
        if firm.resources > 0.5 and random.random() < 0.20:
            if not self.model.universities: return
            uni = random.choice(list(self.model.universities.values()))
            
            firm.resources -= 0.5 
            
            dist = firm.kene_base.distance(uni.kene_base)
            subsidy_mult = self.model.gov.get_subsidy_multiplier(firm)
            # Prob = 20% base * Similarity * Subsidy * Smarts
            prob = 0.20 * (1-dist) * subsidy_mult * (1.0 + firm.absorptive_capacity)
            
            if random.random() < prob:
                firm.kene_base.combine(uni.kene_base, rate=0.1)
                firm.uni_wins += 1
                # REWARD: 10.0
                firm.resources += 10.0

# --- 3. CORPORATE COLLABORATION (Expensive Entry: 1.0) ---
def improved_seek_partners(self):
    # --- CHANGE: COST RAISED TO 1.0 ---
    # Prevents spamming, forces strategic choice
    if self.resources < 1.0: return
    self.resources -= 1.0
    
    sample_size = 20 if self.ownership == 'SOE' else 40
    all_firm_ids = list(self.model.firms.keys())
    candidates = random.sample(all_firm_ids, min(len(all_firm_ids), sample_size))
    
    for pid in candidates:
        if pid == self.unique_id: continue
        if self.model.G_collab.has_edge(self.unique_id, pid): continue
        partner = self.model.firms[pid]
        prob = self.calculate_partnership_prob(partner)
        
        if random.random() < prob:
            self.model.G_collab.add_edge(self.unique_id, pid, type="collaboration", formed_at=self.model.steps)
            
            # Joint Venture Roll
            my_employees = getattr(self, 'employees', [])
            p_employees = getattr(partner, 'employees', [])
            k1 = np.mean([np.sum(p.knowledge.vector) for p in my_employees]) if my_employees else 4.0
            k2 = np.mean([np.sum(p.knowledge.vector) for p in p_employees]) if p_employees else 4.0
            
            # Probability based on combined competence (Max ~10-15%)
            joint_prob = ((k1 + k2) / 10.0) * 0.10 
            
            if random.random() < joint_prob:
                # REWARD: 15.0 EACH
                self.resources += 15.0
                partner.resources += 15.0
                if hasattr(self, 'patents_count'): self.patents_count += 1
                if hasattr(partner, 'patents_count'): partner.patents_count += 1

# --- 4. FOOD CHAIN HEADHUNTER (FINAL) ---
def run_labor_market(model):
    """
    Simulates the predatory labor market. Titans and Middle Class firms 
    poach talent from weaker firms. Tracks mobility events directly.
    """
    # 1. Map Employees to Firms
    all_firms = list(model.firms.values())
    for f in all_firms: f.employees = []
    
    people_source = getattr(model, 'persons', [])
    if isinstance(people_source, dict): people_source = people_source.values()
    
    for p in people_source:
        fid = str(p.firm_id)
        if fid in model.firms: model.firms[fid].employees.append(p)
        elif fid.isdigit() and int(fid) in model.firms: model.firms[int(fid)].employees.append(p)

    # 2. Identify Classes
    solvent_firms = [f for f in all_firms if f.resources > 0]
    if len(solvent_firms) < 10: return
    
    # Sort by Resources (Wealthiest First)
    solvent_firms.sort(key=lambda x: x.resources, reverse=True)
    all_firms.sort(key=lambda x: x.resources, reverse=True)
    
    # Define Tiers
    titans = solvent_firms[:len(solvent_firms)//10]                                  # Top 10%
    middle_class = solvent_firms[len(solvent_firms)//10 : len(solvent_firms)//2]      # Next 40%
    prey_pool = all_firms[-(len(all_firms)//2):]                                      # Bottom 50%
    titan_prey_pool = middle_class + prey_pool[:len(prey_pool)//2]                    # Titans eat Middle + Top of Poor

    # 3. Ensure Counter Exists
    if not hasattr(model, 'mobility_events_this_step'):
        model.mobility_events_this_step = 0

    # 4. Poaching Logic
    def poach(target_pool, source_firm, intensity):
        employees = getattr(source_firm, 'employees', [])
        
        # Constraints: Skeleton Crew (Protect last 5) & Recent Success (Don't poach winners)
        if len(employees) <= 5: return
        if getattr(source_firm, 'patents_this_step', 0) > 0: return

        # Calculate headcount to fire
        count = max(1, int(len(employees) * intensity))
        if len(employees) - count < 5: count = len(employees) - 5
        if count <= 0: return

        # Execute Moves
        for _ in range(count):
            best_worker = max(employees, key=lambda p: np.sum(p.knowledge.vector))
            
            dest = random.choice(target_pool)
            if not hasattr(dest, 'employees'): dest.employees = []
            
            # Move the agent
            employees.remove(best_worker)
            dest.employees.append(best_worker)
            best_worker.firm_id = dest.unique_id
            
            # --- TRACKING UPDATE ---
            model.mobility_events_this_step += 1

    # 5. Execute Cycles
    for victim in prey_pool: 
        poach(middle_class, victim, 0.10)
    for victim in titan_prey_pool: 
        poach(titans, victim, 0.20)

# --- MAIN BLOCK ---
if __name__ == "__main__":
    try:
        print("Applying FULL PATCH: Enhanced Metrics + Micro-Tracking + Dual Scenarios...")
        
        # 

        # --- 1. APPLY LOGIC PATCHES ---
        # A. Core Logic Improvements (Keep existing)
        FirmAgent.do_internal_rd = improved_do_internal_rd
        DepartmentAgent.dept_step = improved_dept_step
        FirmAgent.seek_partners = improved_seek_partners
        MLCMModel.rebuild_macro_trust_network = corrected_rebuild_macro_trust_network
        
        # B. THE "ZERO SUBSIDY" FIX (Corrected Method Name)
        # We must patch 'firm_step', NOT 'step', because that's what MLCMModel calls.
        if not hasattr(FirmAgent, 'original_firm_step'):
            FirmAgent.original_firm_step = FirmAgent.firm_step

        def improved_firm_step_wrapper(self):
            # 1. Initialize Tracker for Data Collector
            self.subsidy_received_this_step = 0.0
            
            # 2. H6 Subsidy Logic (State Shield)
            # If scenario is H6, SOEs get a resource injection
            if getattr(self.model, 'scenario', '') == 'subsidy_h6' and self.ownership == 'SOE':
                 grant = 2.0 # Calibration: Offsets metabolic cost
                 self.resources += grant
                 self.subsidy_received_this_step = grant
            
            # 3. Call Original Logic
            self.original_firm_step()

        FirmAgent.firm_step = improved_firm_step_wrapper
        print("   > FirmAgent.firm_step patched with Subsidy Tracking.")

        # --- 2. SETUP PATHS & DATA ---
        BASE_DIR = r"G:\My Drive\01_PhD Project\30_WIP Dissertation\Code & Outputs\Intermediate Datasets"
        print(f"Loading data from: {BASE_DIR}")
        
        FIRM_DATA_PATH = os.path.join(BASE_DIR, "sim_firm_data.csv")
        PERSON_DATA_PATH = os.path.join(BASE_DIR, "sim_person_data.csv")
        TRUST_NET_PATH = os.path.join(BASE_DIR, "sim_trust_network.gpickle")
        DIST_MAT_PATH = os.path.join(BASE_DIR, "province_distance_matrix.pkl")
        
        if not os.path.exists(FIRM_DATA_PATH): raise FileNotFoundError(FIRM_DATA_PATH)
        firm_data = pd.read_csv(FIRM_DATA_PATH)
        person_data = pd.read_csv(PERSON_DATA_PATH)

        # ID Cleaning
        firm_id_col = next((c for c in firm_data.columns if str(c).lower() in ['id', 'firm_id', 'firmid', 'unique_id']), None)
        if firm_id_col:
            firm_data[firm_id_col] = firm_data[firm_id_col].astype(str)
            if firm_id_col != 'id': firm_data['id'] = firm_data[firm_id_col]
        else: firm_data['id'] = firm_data.index.astype(str)

        person_id_col = next((c for c in person_data.columns if str(c).lower() in ['id', 'person_id', 'personid']), None)
        if person_id_col:
            person_data[person_id_col] = person_data[person_id_col].astype(str)
            if person_id_col != 'id': person_data['id'] = person_data[person_id_col]
        else: person_data['id'] = person_data.index.astype(str)
        if 'firm_id' in person_data.columns: person_data['firm_id'] = person_data['firm_id'].astype(str)
        elif 'FirmID' in person_data.columns: person_data['firm_id'] = person_data['FirmID'].astype(str)

        # DOWNSAMPLING
        SAMPLE_RATIO = 0.25 
        print(f"Downsampling Person Data to {SAMPLE_RATIO*100}%...")
        person_data = person_data.sample(frac=SAMPLE_RATIO, random_state=42)
        
        with open(TRUST_NET_PATH, "rb") as f: trust_network = pickle.load(f)
        mapping = {node: str(node) for node in trust_network.nodes()}
        trust_network = nx.relabel_nodes(trust_network, mapping)
        geog_dist_matrix = {}
        if os.path.exists(DIST_MAT_PATH):
             with open(DIST_MAT_PATH, "rb") as f: geog_dist_matrix = pickle.load(f)

        # --- 3. CONFIGURATION ---
        STEPS = 501 
        AGGREGATION_WINDOW = 5
        
        # STRATEGY SELECTION
        # Un-comment the ONE you are running
        strategies = [
             {"id": "Baseline", "config": {'name': 'Baseline'}}, 
             # {"id": "H6: Subsidy", "config": {'name': 'H6', 'scenario': 'subsidy_h6'}}, 
             # {"id": "H2: Conservative", "config": {'name': 'H2: Conservative Strategy'}}, 
             # {"id": "H2: Progressive", "config": {'name': 'H2: Progressive Strategy'}} 
        ]

        # Generate Scenarios
        scenarios_to_run = []
        for strat in strategies:
            # 1. Normal
            normal_cfg = strat['config'].copy()
            normal_cfg['name'] = f"{strat['id']} (Normal)"
            normal_cfg['enable_turbulence'] = False
            scenarios_to_run.append({"name": normal_cfg['name'], "config": normal_cfg})
            
            # 2. Turbulent
            turb_cfg = strat['config'].copy()
            turb_cfg['name'] = f"{strat['id']} (Turbulent)"
            turb_cfg['enable_turbulence'] = True
            turb_cfg['turbulence_intensity'] = 0.05
            scenarios_to_run.append({"name": turb_cfg['name'], "config": turb_cfg})

        # --- 4. METRIC COLLECTOR ---
        def get_ultimate_metrics(firm, model, accumulated_data):
            fid = str(firm.unique_id)
            current_staff = getattr(firm, 'employees', [])
            
            acc_patents = accumulated_data.get(fid, {}).get('patents', 0)
            acc_uni_wins = accumulated_data.get(fid, {}).get('uni_wins', 0)
            
            partners = []; degree = 0; local_clustering = 0.0; avg_trust = 0.0
            if model.G_collab.has_node(fid):
                partners = list(model.G_collab.neighbors(fid))
                degree = len(partners)
                if degree > 1:
                    local_clustering = nx.clustering(model.G_collab, fid)
                    if model.G_macro_trust.has_node(fid):
                        trust_vals = [model.G_macro_trust[fid][str(p)].get('trust', 0) if model.G_macro_trust.has_edge(fid, str(p)) else 0 for p in partners]
                        avg_trust = np.mean(trust_vals) if trust_vals else 0

            mkt_fit = model.market.get_market_fit(firm.kene_base)
            size = len(current_staff)
            avg_comp = np.mean([np.sum(p.knowledge.vector) for p in current_staff]) if current_staff else 0
            effic = acc_patents / size if size > 0 else 0
            sub_mult = 1.0
            if hasattr(model.gov, 'get_subsidy_multiplier'): sub_mult = model.gov.get_subsidy_multiplier(firm)

            return {
                'FirmID': fid,
                'Patents_5Step_Sum': acc_patents, 
                'Uni_Wins_5Step_Sum': acc_uni_wins, 
                'Resources': firm.resources,
                'Innovation_Efficiency': effic, 
                'MarketFit': mkt_fit, 
                'Collaborations': degree,
                'Network_Clustering': local_clustering, 
                'Avg_SocialCapital': avg_trust,
                'AbsorptiveCap': firm.absorptive_capacity, 
                'HumanCapital': avg_comp, 
                'Firm_Size': size,
                'Is_SOE': 1 if firm.ownership == 'SOE' else 0,
                'Subsidy_Multiplier': sub_mult
            }

        # --- 5. EXECUTION LOOP ---
        quartile_records = []
        watchlist_records = [] 
        
        run_identifier = strategies[0]['id'].replace(":", "").replace(" ", "_")

        for scenario in scenarios_to_run:
            print(f"\n--- SCENARIO START: {scenario['name']} ---")
            random.seed(6); np.random.seed(6)
            
            model = MLCMModel(firm_data=firm_data, person_data=person_data, trust_network=trust_network, geog_dist_matrix=geog_dist_matrix, config=scenario['config'])
            
            # --- CRITICAL: Set Scenario for Patch ---
            model.scenario = scenario['config'].get('scenario', '')
            
            # --- COUNTERS ---
            acc_mobility_events = 0
            acc_subsidy_amount = 0.0

            # --- WATCHLIST ---
            all_soes = [f.unique_id for f in model.firms.values() if f.ownership == 'SOE']
            all_poes = [f.unique_id for f in model.firms.values() if f.ownership != 'SOE']
            watchlist_ids = []
            if all_soes: watchlist_ids.extend(random.sample(all_soes, min(3, len(all_soes))))
            if all_poes: watchlist_ids.extend(random.sample(all_poes, min(3, len(all_poes))))
            watchlist_ids = [str(wid) for wid in watchlist_ids]
            print(f"   > Watchlist IDs: {watchlist_ids}")

            step_accumulator = {}
            
            # Init Employees
            print("   > Building Initial Employee Map...")
            for f in model.firms.values(): f.employees = []
            persons_list = model.persons.values() if isinstance(model.persons, dict) else model.persons
            for p in persons_list:
                fid = str(p.firm_id)
                if fid in model.firms: model.firms[fid].employees.append(p)
                elif fid.isdigit() and int(fid) in model.firms: model.firms[int(fid)].employees.append(p)
            
            # --- STEP LOOP ---
            for step in tqdm(range(STEPS), desc=f"Progress {scenario['name']}"):
                
                # 1. MOBILITY SNAPSHOT (Before Step)
                employee_map_before = {p.unique_id: p.firm_id for p in model.persons.values()}
                
                # 2. RUN STEP (This calls patched firm_step)
                model.step()
                if step > 0: 
                    # Initialize Step Counter
                    model.mobility_events_this_step = 0 
                    
                    # Run Labor Market
                    run_labor_market(model) 
                    
                    # Manual Subsidy Sum (from patched logic)
                    step_subsidies = 0.0
                    for f in model.firms.values():
                        step_subsidies += getattr(f, 'subsidy_received_this_step', 0.0)
                    acc_subsidy_amount += step_subsidies

                # 3. CALCULATE MOBILITY (After Step)
                # We use Snapshot comparison for robustness
                mobility_this_step = 0
                for p in model.persons.values():
                    if p.firm_id != employee_map_before[p.unique_id]:
                        mobility_this_step += 1
                acc_mobility_events += mobility_this_step
                
                # 4. ACCUMULATE FIRM METRICS
                for f in model.firms.values():
                    fid = str(f.unique_id)
                    if fid not in step_accumulator: step_accumulator[fid] = {'patents': 0, 'uni_wins': 0}
                    step_accumulator[fid]['patents'] += getattr(f, 'patents_this_step', 0)
                    step_accumulator[fid]['uni_wins'] += getattr(f, 'uni_wins', 0)
                
                # 5. DATA AGGREGATION
                if step > 0 and step % AGGREGATION_WINDOW == 0:
                    
                    active_firms = [f for f in model.firms.values() if f.resources > -5.0]
                    net_density = nx.density(model.G_collab) if model.G_collab.number_of_nodes() > 0 else 0
                    
                    firm_metrics = [get_ultimate_metrics(f, model, step_accumulator) for f in active_firms]
                    df_step = pd.DataFrame(firm_metrics)
                    
                    if not df_step.empty:
                        # Micro
                        w_data = df_step[df_step['FirmID'].isin(watchlist_ids)].copy()
                        if not w_data.empty:
                            w_data['Step'] = step
                            w_data['Scenario'] = scenario['name']
                            w_data['Global_Mobility'] = acc_mobility_events 
                            w_data['Global_Subsidies'] = acc_subsidy_amount
                            watchlist_records.append(w_data)

                        # Macro
                        df_step = df_step.sort_values(by=['Patents_5Step_Sum', 'MarketFit', 'Resources'], ascending=False)
                        chunks = np.array_split(df_step, 4)
                        for i, chunk in enumerate(chunks):
                            if chunk.empty: continue
                            
                            rec = chunk.mean(numeric_only=True).to_dict()
                            
                            total_in_quartile = len(chunk)
                            soe_count = chunk['Is_SOE'].sum()
                            rec['SOE_Count'] = soe_count
                            rec['POE_Count'] = total_in_quartile - soe_count
                            rec['SOE_Ratio'] = soe_count / total_in_quartile if total_in_quartile > 0 else 0
                            
                            rec['Global_Network_Density'] = net_density
                            rec['Global_Mobility_Events'] = acc_mobility_events
                            rec['Global_Total_Subsidies'] = acc_subsidy_amount
                            
                            rec['Scenario'] = scenario['name']; rec['Step'] = step; rec['Quartile'] = f"Q{i+1}"; rec['Firm_Count'] = len(chunk)
                            quartile_records.append(rec)
                    
                    step_accumulator = {}
                    acc_mobility_events = 0
                    acc_subsidy_amount = 0.0
            
        # 6. SAVE
        df_final = pd.DataFrame(quartile_records)
        q_filename = f"simulation_results_quartiles_{run_identifier}.csv"
        safe_save_csv(df_final, q_filename)
        print(f"Saved Quartile Data to {q_filename}")
        
        if watchlist_records:
            df_micro = pd.concat(watchlist_records)
            m_filename = f"simulation_results_micro_tracking_{run_identifier}.csv"
            safe_save_csv(df_micro, m_filename)
            print(f"Saved Micro-Tracking Data to {m_filename}")
            
        print("Done. Simulation Completed Successfully.")

    except Exception as e:
        print("!!! CRASH !!!")
        traceback.print_exc()