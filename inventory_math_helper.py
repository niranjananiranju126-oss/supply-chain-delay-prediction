import numpy as np


def compute_dynamic_inventory(
    daily_demand: float,
    base_lead_time: float,
    delay_probability: float,
    order_cost: float = 120.0,
    holding_cost_per_unit: float = 12.0,
    service_level_z: float = 1.65,
    max_extra_delay_days: float = 3.5,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict:
    """Computes risk-adjusted lead time, safety stock, ROP, EOQ, and Monte Carlo stockout risk."""
    prob = float(np.clip(delay_probability, 0.0, 0.99))
    expected_delay_buffer = prob * max_extra_delay_days
    effective_lead_time = float(base_lead_time + expected_delay_buffer)

    safety_stock = int(np.ceil(service_level_z * daily_demand * np.sqrt(effective_lead_time)))
    dynamic_rop = int(np.ceil((daily_demand * effective_lead_time) + safety_stock))

    annual_demand = daily_demand * 365.0
    eoq = int(np.ceil(np.sqrt((2.0 * annual_demand * order_cost) / max(holding_cost_per_unit, 0.01))))

    rng = np.random.default_rng(seed)
    lead_time_std = max(0.6, 0.5 + prob * 1.5)
    sim_lead_times = np.clip(
        rng.normal(loc=effective_lead_time, scale=lead_time_std, size=n_simulations),
        0.5,
        30.0,
    )
    sim_daily_demand = np.clip(
        rng.normal(loc=daily_demand, scale=max(0.5, daily_demand * 0.20), size=n_simulations),
        0.0,
        None,
    )
    lead_time_demand = sim_lead_times * sim_daily_demand
    stockout_probability = float((lead_time_demand > dynamic_rop).mean() * 100.0)

    return {
        "effective_lead_time": round(effective_lead_time, 2),
        "delay_buffer_days": round(expected_delay_buffer, 2),
        "safety_stock": safety_stock,
        "dynamic_rop": dynamic_rop,
        "eoq": eoq,
        "stockout_probability": round(stockout_probability, 1),
        "lead_time_demand_samples": lead_time_demand,
    }
