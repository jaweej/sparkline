"""
Generate small energy system LP instances for benchmarking.
"""
import pypsa
import numpy as np
import os

TRAIN_DIR = os.path.join(os.path.dirname(__file__), "instances", "train")
HOLDOUT_DIR = os.path.join(os.path.dirname(__file__), "instances", "holdout")

# Baseline cost assumptions (EUR)
WIND_CAPEX = 1200  # EUR/kW/year annualized
SOLAR_CAPEX = 600  # EUR/kW/year annualized
GAS_MARGINAL = 50  # EUR/MWh


def make_wind_profile(hours, seed):
    """Synthetic wind capacity factors with autocorrelation."""
    rng = np.random.default_rng(seed)
    # AR(1) process, mean ~0.30, bounded [0, 1]
    cf = np.zeros(hours)
    cf[0] = 0.3
    for t in range(1, hours):
        cf[t] = 0.7 * cf[t - 1] + 0.3 * rng.normal(0.3, 0.15)
    return np.clip(cf, 0.0, 1.0)


def make_solar_profile(hours, seed, peak_cf=0.22):
    """Sinusoidal solar profile with noise."""
    rng = np.random.default_rng(seed)
    hour_of_day = np.arange(hours) % 24
    base = np.maximum(0, np.sin(np.pi * (hour_of_day - 6) / 12)) * peak_cf
    noise = rng.normal(0, 0.02, hours)
    return np.clip(base + noise, 0.0, peak_cf)


def make_demand_profile(hours, seed, peak_mw, profile_type="peaky"):
    """Demand profile: flat, peaky, or industrial."""
    rng = np.random.default_rng(seed)
    hour_of_day = np.arange(hours) % 24
    if profile_type == "flat":
        base = np.ones(hours) * 0.85
    elif profile_type == "peaky":
        base = 0.6 + 0.4 * np.sin(np.pi * (hour_of_day - 4) / 16)
    else:  # industrial
        base = np.where((hour_of_day >= 8) & (hour_of_day <= 20), 0.9, 0.5)
    noise = rng.normal(0, 0.02, hours)
    return np.clip(base + noise, 0.3, 1.0) * peak_mw


def generate_instance(seed, hours, peak_demand, line_cap, gas_cost,
                      wind_capex_mult, solar_capex_mult, demand_type):
    """Build a 3-bus PyPSA network and export as MPS."""
    n = pypsa.Network()
    snapshots = range(hours)
    n.set_snapshots(snapshots)

    # 3 buses
    for i in range(3):
        n.add("Bus", f"bus_{i}")

    # Triangle of transmission lines
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        n.add("Line", f"line_{i}_{j}",
              bus0=f"bus_{i}", bus1=f"bus_{j}",
              s_nom=line_cap, s_nom_extendable=False)

    # Wind and solar at each bus (extendable capacity)
    for i in range(3):
        wind_cf = make_wind_profile(hours, seed * 100 + i)
        solar_cf = make_solar_profile(hours, seed * 100 + i + 50)

        n.add("Generator", f"wind_{i}", bus=f"bus_{i}",
              carrier="wind", p_nom_extendable=True,
              capital_cost=WIND_CAPEX * wind_capex_mult,
              marginal_cost=0, p_max_pu=wind_cf)

        n.add("Generator", f"solar_{i}", bus=f"bus_{i}",
              carrier="solar", p_nom_extendable=True,
              capital_cost=SOLAR_CAPEX * solar_capex_mult,
              marginal_cost=0, p_max_pu=solar_cf)

    # Gas peaker at bus 0
    n.add("Generator", "gas_0", bus="bus_0",
          carrier="gas", p_nom_extendable=True,
          capital_cost=100, marginal_cost=gas_cost)

    # Demand at each bus
    demand = make_demand_profile(hours, seed, peak_demand, demand_type)
    for i in range(3):
        share = [0.5, 0.3, 0.2][i]  # bus 0 gets most demand
        n.add("Load", f"load_{i}", bus=f"bus_{i}",
              p_set=demand * share)

    # Build the optimization model and export
    m = n.optimize.create_model()
    return n, m


def generate_suite():
    """Generate train and holdout instance suites."""
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(HOLDOUT_DIR, exist_ok=True)

    rng = np.random.default_rng(42)

    # Parameter combinations
    hours_choices = [24, 48, 72, 168]
    demand_types = ["flat", "peaky", "industrial"]

    def make_params(seed):
        return dict(
            seed=seed,
            hours=int(rng.choice(hours_choices)),
            peak_demand=float(rng.uniform(500, 2000)),
            line_cap=float(rng.uniform(100, 1000)),
            gas_cost=float(rng.uniform(30, 80)),
            wind_capex_mult=float(rng.uniform(0.7, 1.3)),
            solar_capex_mult=float(rng.uniform(0.7, 1.3)),
            demand_type=str(rng.choice(demand_types)),
        )

    for i in range(20):
        params = make_params(i)
        n, m = generate_instance(**params)
        out_path = os.path.join(TRAIN_DIR, f"instance_{i:03d}.lp")
        m.to_file(out_path)
        print(f"Train instance {i}: {params['hours']}h, {params['demand_type']}")

    for i in range(10):
        params = make_params(1000 + i)
        n, m = generate_instance(**params)
        out_path = os.path.join(HOLDOUT_DIR, f"instance_{i:03d}.lp")
        m.to_file(out_path)
        print(f"Holdout instance {i}: {params['hours']}h, {params['demand_type']}")


if __name__ == "__main__":
    generate_suite()
