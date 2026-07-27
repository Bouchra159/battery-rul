"""Translate grading decisions into economic and environmental impact.

A grade is only useful if it drives a decision with value. This module converts a
graded fleet of retired cells into the numbers a business or investor cares about:
how much usable energy is returned to a second life, the resale value recovered,
and the CO2 avoided by reusing cells instead of manufacturing new ones.

All constants are illustrative, clearly-stated assumptions (typical ranges noted)
so the figures are transparent and easy to re-parameterize — not hidden magic.
"""
from dataclasses import dataclass

# --- assumptions (edit to match a specific operation) ---
CELL_NOMINAL_WH = 7.4        # 18650 Li-ion: ~2.0 Ah x 3.7 V (fresh)
SECONDLIFE_VALUE_PER_KWH = 60.0    # USD recovered per usable kWh diverted to
                                   # second life (used-market ~$47-66/kWh)
MANUFACTURING_KG_CO2_PER_KWH = 75.0  # cradle-to-gate cell production
                                     # (~60-106 kg CO2e/kWh in the literature)
# A cell is worth diverting to second life only if healthy enough to be useful.
SECONDLIFE_MIN_SOH = 0.65


@dataclass
class FleetImpact:
    n_cells: int
    n_second_life: int          # grade A or B, healthy enough to reuse
    n_recycle: int
    reused_kwh: float
    value_recovered_usd: float
    co2_avoided_kg: float

    def as_dict(self) -> dict:
        return {
            "n_cells": self.n_cells,
            "n_second_life": self.n_second_life,
            "n_recycle": self.n_recycle,
            "second_life_rate_pct": round(100 * self.n_second_life / max(self.n_cells, 1), 1),
            "reused_kwh": round(self.reused_kwh, 2),
            "value_recovered_usd": round(self.value_recovered_usd, 0),
            "co2_avoided_kg": round(self.co2_avoided_kg, 0),
        }


def fleet_impact(soh_values) -> FleetImpact:
    """Given each cell's estimated SOH, compute the second-life impact of the
    reuse-vs-recycle decision the grader drives."""
    n = len(soh_values)
    reused_kwh = value = co2 = 0.0
    n_reuse = 0
    for soh in soh_values:
        if soh >= SECONDLIFE_MIN_SOH:
            n_reuse += 1
            usable_kwh = CELL_NOMINAL_WH * soh / 1000.0     # Wh -> kWh, derated by SOH
            reused_kwh += usable_kwh
            value += usable_kwh * SECONDLIFE_VALUE_PER_KWH
            # every reused kWh displaces a freshly manufactured kWh
            co2 += usable_kwh * MANUFACTURING_KG_CO2_PER_KWH
    return FleetImpact(n, n_reuse, n - n_reuse, reused_kwh, value, co2)


# A single 18650 cell holds little energy, so a meaningful market anchor is
# energy *processed*, not cell count. Global EV battery retirements are projected
# to reach the order of ~100 GWh/year around 2030 — the scale used below.
ANNUAL_RETIREMENT_GWH_2030 = 100.0


def scale_to_energy(impact: FleetImpact, target_gwh: float = ANNUAL_RETIREMENT_GWH_2030) -> dict:
    """Scale the fleet's *diversion efficiency* (reused kWh per nominal kWh
    processed) up to a target volume of retired capacity — the legible,
    energy-based market figure."""
    fleet_nominal_kwh = impact.n_cells * CELL_NOMINAL_WH / 1000.0
    if fleet_nominal_kwh == 0:
        return {}
    reused_per_nominal = impact.reused_kwh / fleet_nominal_kwh      # kWh reused / kWh processed
    target_kwh = target_gwh * 1e6                                   # GWh -> kWh
    reused_kwh = reused_per_nominal * target_kwh
    return {
        "retired_capacity_processed_GWh": target_gwh,
        "diversion_efficiency_pct": round(100 * reused_per_nominal, 1),
        "reused_GWh": round(reused_kwh / 1e6, 1),
        "value_recovered_usd_M": round(reused_kwh * SECONDLIFE_VALUE_PER_KWH / 1e6, 0),
        "co2_avoided_tonnes": round(reused_kwh * MANUFACTURING_KG_CO2_PER_KWH / 1000, 0),
    }
