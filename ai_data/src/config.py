"""Central configuration for multi-sector energy forecasting and optimization.

Supports three operational modes:
- Household: Residential rooms & major home appliances
- Campus: Institutional buildings (classrooms, labs, hostels, library, auditorium)
- Industrial: Factory lines, chillers, compressors, and warehouses
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

SECTOR_CONFIGS = {
    "Household": {
        "icon": "🏠",
        "subtitle": "Home rooms & appliances — clear Used, Saved & Wasted tracking for families",
        "default_tariff_inr": 6.20,
        "peak_surcharge_factor": 1.15,
        "off_peak_discount_factor": 0.92,
        "night_alert_title": "2:00 AM Home Appliance & Lights Auto-Alert",
        "default_recipient": "Homeowner / Family Member",
        "demo_bill": {
            "consumer_name": "Residential Smart Meter — Home",
            "units_kwh": 640.0,
            "total_bill_inr": 4380.0,
            "fixed_charges_inr": 380.0,
            "peak_units_kwh": 235.0,
            "max_demand_kva": 5.5,
            "power_factor": 0.95,
            "billing_days": 30,
            "history_kwh": [560.0, 595.0, 615.0, 640.0],
        },
        "zones": {
            "Living Room & AC": {
                "base_kw": 0.45,
                "peak_kw": 2.40,
                "hvac_share": 0.58,
                "lighting_share": 0.18,
                "idle_share": 0.16,
                "weekend_factor": 1.25,
                "area_sqm": 45,
                "night_desc": "Living Room AC / TV & Lights",
            },
            "Master & Kids Bedrooms": {
                "base_kw": 0.35,
                "peak_kw": 2.10,
                "hvac_share": 0.62,
                "lighting_share": 0.16,
                "idle_share": 0.14,
                "weekend_factor": 1.15,
                "area_sqm": 50,
                "night_desc": "Bedroom AC / Fans & Lights",
            },
            "Kitchen & Refrigerator": {
                "base_kw": 0.55,
                "peak_kw": 1.85,
                "hvac_share": 0.12,
                "lighting_share": 0.15,
                "idle_share": 0.22,
                "weekend_factor": 1.12,
                "area_sqm": 22,
                "night_desc": "Kitchen Appliances & Lights",
            },
            "Water Heater (Geyser) & Bath": {
                "base_kw": 0.12,
                "peak_kw": 2.20,
                "hvac_share": 0.05,
                "lighting_share": 0.12,
                "idle_share": 0.28,
                "weekend_factor": 1.18,
                "area_sqm": 16,
                "night_desc": "Water Heater / Geyser Left ON",
            },
            "Home Office & EV / Inverter": {
                "base_kw": 0.28,
                "peak_kw": 1.65,
                "hvac_share": 0.22,
                "lighting_share": 0.16,
                "idle_share": 0.26,
                "weekend_factor": 0.90,
                "area_sqm": 20,
                "night_desc": "Desktop / Standby Chargers & Lights",
            },
        },
    },
    "Campus": {
        "icon": "🏫",
        "subtitle": "University & institutional blocks — classrooms, labs, hostels, and peak-demand control",
        "default_tariff_inr": 7.80,
        "peak_surcharge_factor": 1.25,
        "off_peak_discount_factor": 0.90,
        "night_alert_title": "2:00 AM Classroom Lights & Labs Auto-Alert",
        "default_recipient": "Night Caretaker / Lab In-Charge",
        "demo_bill": {
            "consumer_name": "Campus Academic Block A",
            "units_kwh": 18450.0,
            "total_bill_inr": 166565.0,
            "fixed_charges_inr": 24500.0,
            "peak_units_kwh": 7120.0,
            "max_demand_kva": 112.0,
            "power_factor": 0.91,
            "billing_days": 30,
            "history_kwh": [16200.0, 16950.0, 17800.0, 18450.0],
        },
        "zones": {
            "Academic Block A": {
                "base_kw": 42.0,
                "peak_kw": 115.0,
                "hvac_share": 0.48,
                "lighting_share": 0.24,
                "idle_share": 0.16,
                "weekend_factor": 0.28,
                "area_sqm": 4800,
                "night_desc": "Classrooms (Lights & HVAC)",
            },
            "Engineering Lab Block": {
                "base_kw": 55.0,
                "peak_kw": 148.0,
                "hvac_share": 0.40,
                "lighting_share": 0.20,
                "idle_share": 0.22,
                "weekend_factor": 0.35,
                "area_sqm": 5200,
                "night_desc": "Engineering Labs (Equipment, Lights & HVAC)",
            },
            "Hostel & Mess": {
                "base_kw": 68.0,
                "peak_kw": 132.0,
                "hvac_share": 0.32,
                "lighting_share": 0.26,
                "idle_share": 0.18,
                "weekend_factor": 1.05,
                "area_sqm": 7600,
                "night_desc": "Corridor & Common Area Loads",
            },
            "Library & Admin": {
                "base_kw": 26.0,
                "peak_kw": 72.0,
                "hvac_share": 0.54,
                "lighting_share": 0.25,
                "idle_share": 0.12,
                "weekend_factor": 0.45,
                "area_sqm": 3100,
                "night_desc": "Study Halls & Admin",
            },
            "Auditorium & Sports": {
                "base_kw": 18.0,
                "peak_kw": 96.0,
                "hvac_share": 0.56,
                "lighting_share": 0.28,
                "idle_share": 0.10,
                "weekend_factor": 0.65,
                "area_sqm": 3500,
                "night_desc": "Auditorium & Hall Lighting",
            },
        },
    },
    "Industrial": {
        "icon": "🏭",
        "subtitle": "Manufacturing & industrial plant — machine lines, chillers, compressors & HT demand control",
        "default_tariff_inr": 9.10,
        "peak_surcharge_factor": 1.32,
        "off_peak_discount_factor": 0.85,
        "night_alert_title": "2:00 AM Idle Machinery & Plant Leak Auto-Alert",
        "default_recipient": "Plant Shift Supervisor / Maintenance Lead",
        "demo_bill": {
            "consumer_name": "Industrial Plant Unit-1 (HT Meter)",
            "units_kwh": 92400.0,
            "total_bill_inr": 948600.0,
            "fixed_charges_inr": 142000.0,
            "peak_units_kwh": 38900.0,
            "max_demand_kva": 485.0,
            "power_factor": 0.89,
            "billing_days": 30,
            "history_kwh": [84500.0, 87200.0, 89900.0, 92400.0],
        },
        "zones": {
            "CNC & Assembly Line": {
                "base_kw": 120.0,
                "peak_kw": 360.0,
                "hvac_share": 0.22,
                "lighting_share": 0.12,
                "idle_share": 0.24,
                "weekend_factor": 0.30,
                "area_sqm": 6200,
                "night_desc": "CNC Spindles & Assembly Motors Left Idle",
            },
            "Chiller & HVAC Plant": {
                "base_kw": 95.0,
                "peak_kw": 265.0,
                "hvac_share": 0.72,
                "lighting_share": 0.06,
                "idle_share": 0.16,
                "weekend_factor": 0.48,
                "area_sqm": 2800,
                "night_desc": "Process Chiller & Cooling Towers Running Unloaded",
            },
            "Air Compressors & Pumps": {
                "base_kw": 75.0,
                "peak_kw": 195.0,
                "hvac_share": 0.10,
                "lighting_share": 0.08,
                "idle_share": 0.30,
                "weekend_factor": 0.40,
                "area_sqm": 1800,
                "night_desc": "Compressed Air Leak / Unloaded Compressor",
            },
            "Warehouse & Cold Storage": {
                "base_kw": 88.0,
                "peak_kw": 170.0,
                "hvac_share": 0.64,
                "lighting_share": 0.18,
                "idle_share": 0.14,
                "weekend_factor": 0.92,
                "area_sqm": 7400,
                "night_desc": "Warehouse High-Bay Lights & Door Curtain Fault",
            },
            "Packaging & Admin Floor": {
                "base_kw": 42.0,
                "peak_kw": 125.0,
                "hvac_share": 0.38,
                "lighting_share": 0.24,
                "idle_share": 0.20,
                "weekend_factor": 0.25,
                "area_sqm": 3000,
                "night_desc": "Conveyors & Floor Lighting Left ON",
            },
        },
    },
}

# Backward-compatible defaults (Campus)
BUILDING_PROFILES = SECTOR_CONFIGS["Campus"]["zones"]
DEFAULT_BASE_TARIFF_INR = SECTOR_CONFIGS["Campus"]["default_tariff_inr"]
PEAK_HOURS = list(range(10, 17)) + list(range(18, 22))
PEAK_SURCHARGE_FACTOR = 1.25
OFF_PEAK_DISCOUNT_FACTOR = 0.90
DEMAND_CHARGE_INR_PER_KVA = 260.0

# Grid emission factor (CEA India weighted average baseline estimate: kg CO2 per kWh)
CO2_KG_PER_KWH = 0.82

# Model settings
LSTM_LOOKBACK_HOURS = 24
TEST_SPLIT_DAYS = 14
RANDOM_SEED = 42


def get_all_zone_profiles() -> dict[str, dict]:
    """Flatten zone profiles across all sectors for universal lookup."""
    merged: dict[str, dict] = {}
    for cfg in SECTOR_CONFIGS.values():
        merged.update(cfg["zones"])
    return merged
