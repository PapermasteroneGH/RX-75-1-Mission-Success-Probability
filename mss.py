"""
Full Monte Carlo simulation for RX-75 GunTank mission success probability.
Implements all failure models from paper Section 3.5.
Author: Based on Iftitah Ranjana Ahtikiszi et al.
License: MIT
"""

import numpy as np
from scipy.stats import weibull_min, norm, bernoulli
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import random
import multiprocessing as mp
from functools import partial
import time

# ============================================================================
# 1. Component Failure Model (Weibull) - Table 3.5.3.1
# ============================================================================
COMPONENT_SPECS = {
    'motor_left':   {'shape': 0.85, 'scale_hr': 833,   'critical': True},
    'motor_right':  {'shape': 0.85, 'scale_hr': 833,   'critical': True},
    'battery':      {'shape': 1.10, 'scale_hr': 1250,  'critical': True},
    'comm_module':  {'shape': 1.00, 'scale_hr': 2000,  'critical': True},
    'servo_arm':    {'shape': 0.95, 'scale_hr': 3333,  'critical': False},
    'sensor_imu':   {'shape': 1.05, 'scale_hr': 2500,  'critical': False}
}

def sample_failure_time(shape: float, scale_hr: float) -> float:
    """Return failure time in seconds."""
    return weibull_min.rvs(shape, scale=scale_hr * 3600)

def sample_all_failure_times() -> Dict[str, float]:
    """Return dict of component name -> failure time (seconds)."""
    return {name: sample_failure_time(spec['shape'], spec['scale_hr'])
            for name, spec in COMPONENT_SPECS.items()}

# ============================================================================
# 2. Mobility Failure Model (State Mobility Reliability)
# ============================================================================
class MobilityModel:
    """State Mobility Reliability based on terrain class."""
    
    # SMR values from literature (tracked vehicle on different terrains)
    SMR_TABLE = {
        'hard_surface': 0.99,
        'soft_soil_low_slope': 0.91,     # slope <=15°
        'soft_soil_mod_slope': 0.83,     # slope 15-25°
        'soft_soil_high_slope': 0.65,    # slope >25°, mission failure likely
        'water': 0.95,                    # temporary shallow water
        'rubble': 0.75
    }
    
    # Transition probabilities between terrain types (simplified)
    TRANSITION_MATRIX = {
        'hard_surface': {'hard_surface': 0.80, 'soft_soil_low_slope': 0.15, 'rubble': 0.05},
        'soft_soil_low_slope': {'soft_soil_low_slope': 0.70, 'soft_soil_mod_slope': 0.20, 'hard_surface': 0.10},
        'soft_soil_mod_slope': {'soft_soil_mod_slope': 0.60, 'soft_soil_high_slope': 0.25, 'soft_soil_low_slope': 0.15},
        'soft_soil_high_slope': {'soft_soil_high_slope': 0.50, 'soft_soil_mod_slope': 0.30, 'rubble': 0.20},
        'rubble': {'rubble': 0.60, 'hard_surface': 0.20, 'soft_soil_low_slope': 0.20},
        'water': {'water': 0.70, 'hard_surface': 0.30}
    }
    
    def __init__(self, initial_terrain='hard_surface'):
        self.current_terrain = initial_terrain
        self.smr = self.SMR_TABLE[initial_terrain]
    
    def update(self, dt_sec: float, mission_fraction: float):
        """Update terrain stochastically based on mission progress."""
        # Terrain changes every ~30 sec of mission time
        if random.random() < dt_sec / 30.0:
            trans_probs = self.TRANSITION_MATRIX[self.current_terrain]
            new_terrain = random.choices(list(trans_probs.keys()), weights=trans_probs.values())[0]
            self.current_terrain = new_terrain
            self.smr = self.SMR_TABLE[new_terrain]
        # For very steep slopes or extreme terrain, SMR can degrade further
        if self.current_terrain == 'soft_soil_high_slope':
            self.smr *= (1 - 0.01 * (mission_fraction * 100))  # gradual degradation
    
    def success_probability(self) -> float:
        """Probability of successful mobility in this time step."""
        return self.smr

# ============================================================================
# 3. Communication Reliability Model
# ============================================================================
class CommunicationModel:
    """
    P_comm(d) = exp(-alpha*d - beta)  (exponential decay with distance)
    Latency ~ N(mu, sigma)
    """
    def __init__(self, alpha: float = 0.008, beta: float = 0.15, 
                 mu_latency_ms: float = 80.0, sigma_latency_ms: float = 45.0):
        self.alpha = alpha
        self.beta = beta
        self.mu_latency = mu_latency_ms / 1000.0   # convert to seconds
        self.sigma_latency = sigma_latency_ms / 1000.0
        self.distance_km = 0.0   # start at base
    
    def update_distance(self, mission_fraction: float, max_distance_km: float = 15.0):
        """Distance increases linearly with mission progress for reconnaissance."""
        self.distance_km = mission_fraction * max_distance_km
    
    def packet_success_probability(self) -> float:
        """Probability that a single packet is successfully received."""
        return np.exp(-self.alpha * self.distance_km - self.beta)
    
    def latency_seconds(self) -> float:
        """Sample latency from normal distribution (clipped to non-negative)."""
        return max(0.0, norm.rvs(loc=self.mu_latency, scale=self.sigma_latency))
    
    def link_ok(self, max_latency_sec: float = 0.5, min_packet_success: float = 0.7) -> bool:
        """Check if communication link meets mission requirements."""
        p_packet = self.packet_success_probability()
        if p_packet < min_packet_success:
            return False
        latency = self.latency_seconds()
        if latency > max_latency_sec:
            return False
        return True

# ============================================================================
# 4. Combat / Adversarial Engagement Model
# ============================================================================
def combat_success_probability(num_units: int, P_hit: float, P_pen: float, P_ew: float) -> float:
    """
    Equation from Section 3.5.3.4:
    P_combat = [1 - (1 - 1/N)^(N * P_hit * P_pen)] * (1 - P_ew)
    """
    if num_units <= 0:
        return 0.0
    exponent = num_units * P_hit * P_pen
    term = 1.0 - (1.0 - 1.0/num_units) ** exponent if num_units > 1 else P_hit * P_pen
    return term * (1.0 - P_ew)

def combat_engagement_success(num_units: int, ew_active: bool, 
                              P_hit: float = 0.70, P_pen: float = 0.65) -> bool:
    """Return True if engagement succeeds stochastically."""
    P_ew = 0.18 if ew_active else 0.0
    p_success = combat_success_probability(num_units, P_hit, P_pen, P_ew)
    return random.random() < p_success

# ============================================================================
# 5. Mission Scenario Definitions (Table 3.5.5)
# ============================================================================
@dataclass
class MissionScenario:
    name: str
    duration_sec: float
    swarm_size: int
    terrain_initial: str
    max_comm_distance_km: float
    enemy_present: bool
    ew_present: bool
    required_successful_units: Optional[int] = None   # for swarm integrity
    min_units_alive_fraction: float = 0.6             # default
    
    # Combat parameters for direct engagement
    combat_hit_prob: float = 0.70
    combat_pen_prob: float = 0.65
    
    # Communication requirements
    max_latency_sec: float = 0.5
    min_packet_success: float = 0.7

# Predefined scenarios from paper
SCENARIOS = {
    'recon': MissionScenario(
        name="Reconnaissance / ISR",
        duration_sec=7200,          # 2 hours
        swarm_size=1,
        terrain_initial='hard_surface',
        max_comm_distance_km=15.0,
        enemy_present=False,
        ew_present=False,
        required_successful_units=1
    ),
    'direct_fire': MissionScenario(
        name="Direct Fire Engagement",
        duration_sec=3600,
        swarm_size=10,
        terrain_initial='hard_surface',
        max_comm_distance_km=5.0,
        enemy_present=True,
        ew_present=False,
        required_successful_units=6,   # at least 6 of 10 survive
        min_units_alive_fraction=0.6
    ),
    'direct_fire_ew': MissionScenario(
        name="Direct Fire Engagement (with EW)",
        duration_sec=3600,
        swarm_size=10,
        terrain_initial='hard_surface',
        max_comm_distance_km=5.0,
        enemy_present=True,
        ew_present=True,
        required_successful_units=6,
        min_units_alive_fraction=0.6
    ),
    'hold_secure': MissionScenario(
        name="Swarm Hold-and-Secure",
        duration_sec=2700,          # 45 minutes
        swarm_size=20,
        terrain_initial='hard_surface',
        max_comm_distance_km=2.0,   # short range perimeter
        enemy_present=True,
        ew_present=False,
        required_successful_units=12,
        min_units_alive_fraction=0.6
    ),
    'counter_drone': MissionScenario(
        name="Counter-Drone Air Defense",
        duration_sec=2700,          # 45 min (30 active + 15 reposition)
        swarm_size=12,
        terrain_initial='hard_surface',
        max_comm_distance_km=3.0,
        enemy_present=True,
        ew_present=False,
        required_successful_units=10,  # 10 of 12 functional at end (approx)
        min_units_alive_fraction=0.83
    )
}

# ============================================================================
# 6. Single Unit Simulation (Time-stepped)
# ============================================================================
class UnitState:
    """State of one GunTank unit during mission."""
    def __init__(self, unit_id: int, scenario: MissionScenario):
        self.id = unit_id
        self.alive = True
        self.failure_time = None
        self.failure_component = None
        self.component_failures = sample_all_failure_times()
        self.mobility = MobilityModel(initial_terrain=scenario.terrain_initial)
        self.comm = CommunicationModel()
        self.last_comm_check_ok = True
        self.engagement_success = False   # for direct fire scenarios
        
    def update(self, t_sec: float, mission_fraction: float, scenario: MissionScenario) -> bool:
        """
        Update state at current time. Return False if unit fails.
        """
        if not self.alive:
            return False
        
        # Check component failures
        for comp, fail_time in self.component_failures.items():
            if fail_time <= t_sec:
                self.alive = False
                self.failure_time = t_sec
                self.failure_component = comp
                return False
        
        # Mobility check (sample SMR probability)
        self.mobility.update(dt_sec=0.5, mission_fraction=mission_fraction)
        if random.random() > self.mobility.success_probability():
            self.alive = False
            self.failure_component = "mobility"
            return False
        
        # Communication check (only required if mission needs command link)
        if scenario.max_comm_distance_km > 0:
            self.comm.update_distance(mission_fraction, scenario.max_comm_distance_km)
            if not self.comm.link_ok(scenario.max_latency_sec, scenario.min_packet_success):
                # Single lost link is not fatal; but persistent loss >30 sec fails mission
                # Simplified here: if link fails at any point, unit cannot complete
                self.alive = False
                self.failure_component = "communication"
                return False
        
        return True

# ============================================================================
# 7. Full Swarm Mission Simulation
# ============================================================================
def simulate_mission(scenario: MissionScenario, dt: float = 0.5) -> Tuple[bool, Dict]:
    """
    Simulate one complete mission for a swarm of units.
    Returns (mission_success, diagnostics).
    """
    # Initialize swarm units
    units = [UnitState(i, scenario) for i in range(scenario.swarm_size)]
    
    # Enemy engagement timing: occurs at a random mission phase (only once for simplicity)
    engagement_time = None
    if scenario.enemy_present:
        engagement_time = random.uniform(0.3, 0.8) * scenario.duration_sec
    
    t = 0.0
    success = False
    diagnostics = {
        'units_alive_at_end': 0,
        'units_engaged': 0,
        'engagement_success': False,
        'failure_reasons': []
    }
    
    while t <= scenario.duration_sec:
        mission_frac = t / scenario.duration_sec
        
        # Update each unit
        alive_count = 0
        for unit in units:
            if not unit.alive:
                continue
            if unit.update(t, mission_frac, scenario):
                alive_count += 1
            else:
                diagnostics['failure_reasons'].append(unit.failure_component)
        
        # Check swarm integrity requirement
        required_alive = scenario.required_successful_units
        if required_alive is None:
            required_alive = int(scenario.min_units_alive_fraction * scenario.swarm_size)
        
        if alive_count < required_alive:
            # Not enough units left to complete mission
            return False, diagnostics
        
        # Combat engagement at specified time
        if scenario.enemy_present and engagement_time is not None and t >= engagement_time:
            if not diagnostics['engagement_success']:  # only once
                # All alive units participate
                participating = [u for u in units if u.alive]
                success_eng = combat_engagement_success(
                    len(participating), 
                    scenario.ew_present,
                    scenario.combat_hit_prob,
                    scenario.combat_pen_prob
                )
                diagnostics['engagement_success'] = success_eng
                diagnostics['units_engaged'] = len(participating)
                if not success_eng:
                    # Engagement failure may cause mission failure depending on scenario
                    # For direct fire/hold-secure, failure of engagement = mission failure
                    if scenario.name != "Counter-Drone Air Defense":  # counter-drone can sometimes survive
                        return False, diagnostics
                # Set engagement_time to None to avoid re-trigger
                engagement_time = None
        
        t += dt
    
    # Mission end: check final conditions
    final_alive = sum(1 for u in units if u.alive)
    diagnostics['units_alive_at_end'] = final_alive
    
    success = (final_alive >= required_alive)
    if scenario.enemy_present:
        success = success and diagnostics['engagement_success']
    
    return success, diagnostics

# ============================================================================
# 8. Monte Carlo Engine (Parallel)
# ============================================================================
def _trial_worker(args):
    """Worker function for parallel Monte Carlo (must be at module level for pickling)."""
    scenario, _ = args
    success, diag = simulate_mission(scenario)
    return success, diag

def run_monte_carlo(scenario: MissionScenario, num_trials: int = 10000, 
                    n_workers: Optional[int] = None) -> Dict:
    """
    Run parallel Monte Carlo simulation.
    Returns dict with success probability, CI, and detailed stats.
    """
    if n_workers is None:
        n_workers = mp.cpu_count()
    
    start_time = time.time()
    
    # Use multiprocessing pool with starmap
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_trial_worker, [(scenario, i) for i in range(num_trials)])
    
    successes = [r[0] for r in results]
    p_success = np.mean(successes)
    se = np.sqrt(p_success * (1 - p_success) / num_trials)
    ci95 = 1.96 * se
    
    # Collect failure reason frequencies
    failure_reasons = []
    for _, diag in results:
        if not diag['engagement_success'] and 'engagement_success' in diag:
            failure_reasons.append('engagement')
        failure_reasons.extend(diag.get('failure_reasons', []))
    
    reason_counts = {}
    for r in failure_reasons:
        reason_counts[r] = reason_counts.get(r, 0) + 1
    
    elapsed = time.time() - start_time
    
    return {
        'scenario': scenario.name,
        'trials': num_trials,
        'p_success': p_success,
        'ci95': ci95,
        'lower_bound': p_success - ci95,
        'upper_bound': p_success + ci95,
        'failure_reason_counts': reason_counts,
        'mean_units_alive': np.mean([d['units_alive_at_end'] for _, d in results]),
        'elapsed_seconds': elapsed
    }

# ============================================================================
# 9. Sensitivity Analysis (Sobol indices, requires SALib)
# ============================================================================
def run_sensitivity_analysis(scenario_name: str, num_samples: int = 2000):
    """
    Optional sensitivity analysis using SALib library.
    Install: pip install SALib
    """
    try:
        from SALib.sample import saltelli
        from SALib.analyze import sobol
    except ImportError:
        print("SALib not installed. Skipping sensitivity analysis.")
        return None
    
    problem = {
        'num_vars': 5,
        'names': ['P_hit', 'P_pen', 'P_ew', 'terrain_SMR_base', 'comm_alpha'],
        'bounds': [[0.5, 0.9], [0.5, 0.85], [0.0, 0.3], [0.7, 0.99], [0.005, 0.015]]
    }
    
    param_values = saltelli.sample(problem, num_samples)
    
    # Define a wrapper that computes P_success for given parameters
    def evaluate(params):
        P_hit, P_pen, P_ew, smr_base, alpha = params
        # Modify scenario accordingly
        scenario = SCENARIOS[scenario_name]
        # Override parameters
        scenario.combat_hit_prob = P_hit
        scenario.combat_pen_prob = P_pen
        scenario.ew_present = (P_ew > 0.1)
        # For terrain, we would adjust mobility SMR table, but simplified:
        # Here we just run a small Monte Carlo for each parameter set
        # This is expensive; for demo we run only 100 trials per sample
        results = [simulate_mission(scenario)[0] for _ in range(100)]
        return np.mean(results)
    
    Y = np.array([evaluate(p) for p in param_values])
    Si = sobol.analyze(problem, Y, print_to_console=False)
    return Si

# ============================================================================
# 10. Main Execution
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("RX-75 GunTank Mission Success Probability Monte Carlo Simulation")
    print("Based on paper Section 3.5")
    print("=" * 70)
    
    # Run for each scenario (using fewer trials for quick demo; increase for paper)
    NUM_TRIALS = 5000   # set to 10000 for final results
    results_list = []
    
    for key in ['recon', 'direct_fire', 'direct_fire_ew', 'hold_secure', 'counter_drone']:
        scenario = SCENARIOS[key]
        print(f"\nRunning {scenario.name} (N={scenario.swarm_size})...")
        res = run_monte_carlo(scenario, num_trials=NUM_TRIALS)
        results_list.append(res)
        print(f"  P_success = {res['p_success']:.4f} ± {res['ci95']:.4f} (95% CI)")
        print(f"  Mean units alive at end: {res['mean_units_alive']:.2f}")
        print(f"  Failure reasons: {res['failure_reason_counts']}")
        print(f"  Time: {res['elapsed_seconds']:.2f} sec")
    
    # Print summary table (like Table 3.5.5)
    print("\n" + "=" * 70)
    print("Summary Table (cf. Table 3.5.5 in paper)")
    print("-" * 70)
    print(f"{'Scenario':<35} {'Swarm Size':>10} {'P_success':>12} {'95% CI':>12}")
    print("-" * 70)
    for res in results_list:
        # Actually extract swarm size from original scenario
        orig = [s for s in SCENARIOS.values() if s.name == res['scenario']][0]
        print(f"{res['scenario']:<35} {orig.swarm_size:>10} {res['p_success']:>10.3f} ± {res['ci95']:>8.4f}")
    print("=" * 70)