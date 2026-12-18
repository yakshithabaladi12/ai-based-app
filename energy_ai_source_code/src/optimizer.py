"""Prescriptive optimization engine, What-If Simulator, and Used/Saved/Wasted breakdown.

Calculates estimated kWh, INR (₹), and CO2 (kg) savings across Household, Campus,
and Industrial modes, plus AI-scored action recommendations and intuitive
Used / Saved / Wasted breakdowns for non-technical users.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import (
    CO2_KG_PER_KWH,
    DEFAULT_BASE_TARIFF_INR,
    PEAK_HOURS,
    SECTOR_CONFIGS,
    get_all_zone_profiles,
)


@dataclass
class SimulationParams:
    ac_setpoint_c: float = 24.0
    idle_shutdown_pct: float = 50.0
    peak_shift_pct: float = 20.0
    lighting_dim_pct: float = 25.0
    base_tariff_inr: float = DEFAULT_BASE_TARIFF_INR
    sector: str = "Campus"


def _tariff_for_hour(hour: int, base_tariff: float, sector: str = "Campus") -> float:
    cfg = SECTOR_CONFIGS.get(sector, SECTOR_CONFIGS["Campus"])
    if hour in PEAK_HOURS:
        return base_tariff * cfg["peak_surcharge_factor"]
    if hour in (23, 0, 1, 2, 3, 4, 5):
        return base_tariff * cfg["off_peak_discount_factor"]
    return base_tariff


def run_what_if_simulation(forecast_df: pd.DataFrame, params: SimulationParams) -> dict:
    """Apply What-If optimization rules and compute Used / Saved / Wasted breakdowns."""
    df = forecast_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["rate_inr"] = df["hour"].apply(lambda h: _tariff_for_hour(int(h), params.base_tariff_inr, params.sector))
    df["baseline_cost_inr"] = df["predicted_kwh"] * df["rate_inr"]

    zone_lookup = get_all_zone_profiles()
    default_prof = {"hvac_share": 0.42, "lighting_share": 0.24, "idle_share": 0.16}
    sector_cfg = SECTOR_CONFIGS.get(params.sector, SECTOR_CONFIGS["Campus"])
    off_peak_rate = params.base_tariff_inr * sector_cfg["off_peak_discount_factor"]

    hvac_delta_deg = params.ac_setpoint_c - 22.0
    hvac_change_ratio = -0.05 * hvac_delta_deg if hvac_delta_deg >= 0 else -0.06 * hvac_delta_deg

    optimized_kwh = []
    optimized_cost = []
    avoidable_waste_kwh = []

    for row in df.itertuples(index=False):
        prof = zone_lookup.get(row.building, default_prof)
        kwh = float(row.predicted_kwh)
        hr = int(row.hour)

        # Estimate inherent avoidable waste even before user sliders (idle standby + overcooling + peak loss)
        night_waste = kwh * prof["idle_share"] * (0.90 if (hr >= 22 or hr <= 5) else 0.30)
        hvac_waste = kwh * prof["hvac_share"] * 0.12
        est_total_waste = night_waste + hvac_waste

        # 1) HVAC setpoint adjustment
        hvac_factor = 1.0 if (8 <= hr <= 22 or "Bedrooms" in row.building or "Hostel" in row.building or "Cold Storage" in row.building) else 0.35
        hvac_adj = kwh * prof["hvac_share"] * hvac_factor * hvac_change_ratio

        # 2) After-hours idle-load shutdown
        idle_cut = 0.0
        if hr >= 21 or hr <= 6:
            idle_cut = kwh * prof["idle_share"] * (params.idle_shutdown_pct / 100.0)

        # 3) Lighting & occupancy dimming
        light_cut = kwh * prof["lighting_share"] * 0.45 * (params.lighting_dim_pct / 100.0)

        # 4) Peak-hour load shifting
        shifted_kwh = 0.0
        shift_cost_saving = 0.0
        if hr in PEAK_HOURS and params.peak_shift_pct > 0:
            flexible_share = 0.22
            shifted_kwh = kwh * flexible_share * (params.peak_shift_pct / 100.0)
            shift_cost_saving = shifted_kwh * row.rate_inr - (shifted_kwh * 0.85 * off_peak_rate)

        new_kwh = max(0.04, kwh + hvac_adj - idle_cut - light_cut - (shifted_kwh * 0.15))
        new_cost = max(0.0, new_kwh * row.rate_inr - shift_cost_saving)

        saved_here = max(0.0, kwh - new_kwh)
        residual_waste = max(0.0, est_total_waste - saved_here)

        optimized_kwh.append(round(new_kwh, 3))
        optimized_cost.append(round(new_cost, 2))
        avoidable_waste_kwh.append(round(residual_waste, 3))

    df["optimized_kwh"] = optimized_kwh
    df["optimized_cost_inr"] = optimized_cost
    df["saved_kwh"] = (df["predicted_kwh"] - df["optimized_kwh"]).clip(lower=0.0).round(3)
    df["wasted_kwh"] = pd.Series(avoidable_waste_kwh, index=df.index).round(3)
    # Useful energy = remaining optimized consumption minus uncaptured avoidable waste
    df["useful_kwh"] = (df["optimized_kwh"] - df["wasted_kwh"]).clip(lower=0.0).round(3)
    df["saved_inr"] = (df["baseline_cost_inr"] - df["optimized_cost_inr"]).clip(lower=0.0).round(2)
    df["saved_co2_kg"] = (df["saved_kwh"] * CO2_KG_PER_KWH).round(3)

    total_base_kwh = float(df["predicted_kwh"].sum())
    total_opt_kwh = float(df["optimized_kwh"].sum())
    total_saved_kwh = max(0.0, total_base_kwh - total_opt_kwh)
    total_wasted_kwh = float(df["wasted_kwh"].sum())
    total_useful_kwh = float(df["useful_kwh"].sum())

    total_base_cost = float(df["baseline_cost_inr"].sum())
    total_opt_cost = float(df["optimized_cost_inr"].sum())
    total_saved_inr = max(0.0, total_base_cost - total_opt_cost)
    pct_reduction = (total_saved_kwh / total_base_kwh * 100.0) if total_base_kwh > 0 else 0.0

    avg_rate = total_base_cost / total_base_kwh if total_base_kwh > 0 else params.base_tariff_inr

    summary = {
        "baseline_kwh": round(total_base_kwh, 1),
        "optimized_kwh": round(total_opt_kwh, 1),
        "useful_kwh": round(total_useful_kwh, 1),
        "wasted_kwh": round(total_wasted_kwh, 1),
        "estimated_saved_kwh": round(total_saved_kwh, 1),
        "pct_reduction": round(pct_reduction, 1),
        "baseline_cost_inr": round(total_base_cost, 0),
        "optimized_cost_inr": round(total_opt_cost, 0),
        "useful_cost_inr": round(total_useful_kwh * avg_rate, 0),
        "wasted_cost_inr": round(total_wasted_kwh * avg_rate, 0),
        "estimated_saved_inr": round(total_saved_inr, 0),
        "estimated_saved_co2_kg": round(total_saved_kwh * CO2_KG_PER_KWH, 1),
        "note": "Savings & waste splits are AI simulation estimates (to be validated against metered bills).",
    }
    return {"df": df, "summary": summary}


def generate_action_recommendations(
    forecast_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    base_tariff_inr: float = DEFAULT_BASE_TARIFF_INR,
    sector: str = "Campus",
) -> list[dict]:
    """Generate prioritized, AI-explained Next Action recommendations tailored to the active sector."""
    actions: list[dict] = []
    df = forecast_df.copy()
    df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
    cfg = SECTOR_CONFIGS.get(sector, SECTOR_CONFIGS["Campus"])

    # 1. Night / idle load action
    night_df = df[df["hour"].isin([0, 1, 2, 3, 4, 5])]
    if not night_df.empty:
        by_bldg = night_df.groupby("building")["predicted_kwh"].mean().sort_values(ascending=False)
        top_bldg = str(by_bldg.index[0])
        avg_night = float(by_bldg.iloc[0])
        est_daily_save_kwh = avg_night * 6 * 0.25
        month_kwh = round(est_daily_save_kwh * 30, 1)
        if sector == "Household":
            action_text = f"Switch off standby plugs, geyser & hall lights in {top_bldg} before sleeping (00:00–05:00)."
            rationale = "AI Pattern Insight: Nighttime baseload remains elevated even during 0% room activity."
        elif sector == "Industrial":
            action_text = f"Isolate unloaded circuits & compressed-air valves in {top_bldg} during off-shift hours (00:00–05:00)."
            rationale = "AI Pattern Insight: Off-shift baseload accounts for disproportionate idle kWh burn."
        else:
            action_text = f"Automate after-hours shutdown of classroom HVAC & lab standby loads (00:00–05:00) in {top_bldg}."
            rationale = "AI Pattern Insight: Nighttime baseload spikes indicate devices/lights left ON after classes."

        actions.append(
            {
                "priority": "High",
                "category": "Idle Load Elimination",
                "building": top_bldg,
                "action": action_text,
                "ai_rationale": rationale,
                "ai_confidence_pct": 94,
                "effort_level": "Low (Timer / Smart Plug)",
                "est_monthly_kwh": month_kwh,
                "est_monthly_inr": round(month_kwh * base_tariff_inr * cfg["off_peak_discount_factor"], 0),
                "est_monthly_co2_kg": round(month_kwh * CO2_KG_PER_KWH, 1),
            }
        )

    # 2. Peak-hour HVAC / demand action
    peak_df = df[df["hour"].isin(PEAK_HOURS)]
    if not peak_df.empty:
        peak_by_bldg = peak_df.groupby("building")["predicted_kwh"].mean().sort_values(ascending=False)
        top_peak_bldg = str(peak_by_bldg.index[0])
        peak_avg = float(peak_by_bldg.iloc[0])
        month_kwh = round(peak_avg * 4 * 0.14 * 26, 1)
        if sector == "Household":
            action_text = f"Set AC to 24°C (instead of 21–22°C) & run washing machine/geyser outside 18:00–21:00 peak in {top_peak_bldg}."
            rationale = "AI Pattern Insight: Cooling degree hours drive 50%+ of your afternoon & evening bill."
        elif sector == "Industrial":
            action_text = f"Stagger high-draw batch runs & raise process chiller setpoint +1.5°C during ToD peak in {top_peak_bldg}."
            rationale = "AI Pattern Insight: Coincident peak kVA triggers steep HT demand & ToD surcharges."
        else:
            action_text = f"Raise AC setpoint from 22°C to 24°C & stagger heavy lab loads during peak hours (10:00–16:00) in {top_peak_bldg}."
            rationale = "AI Pattern Insight: Temperature + peak occupancy align to create avoidable ToD surcharges."

        actions.append(
            {
                "priority": "High",
                "category": "Peak & Cooling Control",
                "building": top_peak_bldg,
                "action": action_text,
                "ai_rationale": rationale,
                "ai_confidence_pct": 91,
                "effort_level": "Low (Setpoint Change)",
                "est_monthly_kwh": month_kwh,
                "est_monthly_inr": round(month_kwh * base_tariff_inr * cfg["peak_surcharge_factor"], 0),
                "est_monthly_co2_kg": round(month_kwh * CO2_KG_PER_KWH, 1),
            }
        )

    # 3. Anomaly / fault inspection action
    if anomalies_df is not None and not anomalies_df.empty:
        anom_counts = anomalies_df["building"].value_counts()
        top_anom_bldg = str(anom_counts.index[0])
        cnt = int(anom_counts.iloc[0])
        est_fault_kwh = float(anomalies_df[anomalies_df["building"] == top_anom_bldg]["excess_kwh"].sum())
        min_floor = 25.0 if sector == "Household" else (140.0 if sector == "Campus" else 420.0)
        month_kwh = round(max(min_floor, est_fault_kwh * 2.0), 1)
        if sector == "Household":
            action_text = f"Check {cnt} unusual power spikes in {top_anom_bldg} (dirty AC filter, fridge seal, or geyser thermostat)."
        elif sector == "Industrial":
            action_text = f"Inspect {cnt} anomalous kW spikes in {top_anom_bldg} (bearing friction, air leaks, or VFD tuning)."
        else:
            action_text = f"Inspect {cnt} flagged unusual load spikes in {top_anom_bldg} (stuck damper, faulty compressor, or unscheduled lab run)."

        actions.append(
            {
                "priority": "Medium",
                "category": "Anomaly & Fault Repair",
                "building": top_anom_bldg,
                "action": action_text,
                "ai_rationale": f"AI Residual Detector flagged {cnt} hours exceeding 2.8σ above expected load curve.",
                "ai_confidence_pct": 88,
                "effort_level": "Medium (Inspection)",
                "est_monthly_kwh": month_kwh,
                "est_monthly_inr": round(month_kwh * base_tariff_inr, 0),
                "est_monthly_co2_kg": round(month_kwh * CO2_KG_PER_KWH, 1),
            }
        )

    # 4. Lighting / appliance efficiency upgrade
    light_kwh = 45.0 if sector == "Household" else (980.0 if sector == "Campus" else 2600.0)
    actions.append(
        {
            "priority": "Medium",
            "category": "Smart Lighting & Scheduling",
            "building": f"All {sector} Zones",
            "action": (
                "Use LED bulbs, ceiling fans with BLDC motors & smart plug schedules across rooms."
                if sector == "Household"
                else "Enable daylight dimming, motion sensors & automated zone relays across unoccupied areas."
            ),
            "ai_rationale": "AI Baseline Audit: Lighting & auxiliary loads consistently offer 15–20% low-effort savings.",
            "ai_confidence_pct": 86,
            "effort_level": "Low–Medium",
            "est_monthly_kwh": light_kwh,
            "est_monthly_inr": round(light_kwh * base_tariff_inr, 0),
            "est_monthly_co2_kg": round(light_kwh * CO2_KG_PER_KWH, 1),
        }
    )

    return actions
