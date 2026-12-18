"""Real-world electricity bill OCR, pattern analysis, and next-month bill predictor.

Supports camera captures, uploaded images (PNG/JPG), and PDF utility bills.
Extracts text via RapidOCR / pypdf, parses structured billing metrics, diagnoses
usage & tariff patterns, and forecasts next-month unoptimized vs reduced bills.
"""

from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from pypdf import PdfReader

from src.config import CO2_KG_PER_KWH, DEFAULT_BASE_TARIFF_INR, SECTOR_CONFIGS

try:
    from rapidocr_onnxruntime import RapidOCR

    _OCR_ENGINE = RapidOCR()
except Exception:
    _OCR_ENGINE = None


def extract_text_from_image(image_bytes: bytes) -> tuple[str, str]:
    """Run RapidOCR on an uploaded or camera-captured bill image."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")

    # Upscale small camera/mobile photos for cleaner digit recognition
    w, h = img.size
    if max(w, h) < 1200:
        scale = 1200 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    gray = ImageOps.grayscale(img)
    enhanced = ImageEnhance.Contrast(gray).enhance(1.6)
    img_np = np.array(enhanced.convert("RGB"))

    if _OCR_ENGINE is None:
        return "", "RapidOCR is not installed; please enter or edit bill values manually."

    result, _ = _OCR_ENGINE(img_np)
    if not result:
        return "", "No readable text detected in image. Try better lighting or edit fields manually."

    lines = [item[1] for item in result if len(item) >= 2 and item[1]]
    return "\n".join(lines), "RapidOCR extraction succeeded"


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[str, str]:
    """Extract text from a PDF electricity bill using pypdf."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pages_text.append(txt)
    full_text = "\n".join(pages_text).strip()
    if not full_text:
        return "", "PDF appears to be scanned without embedded text; upload a photo/screenshot for OCR."
    return full_text, f"Extracted text from {len(reader.pages)} PDF page(s)"


def _first_float(patterns: list[str], text: str) -> float | None:
    """Return first matched numeric value across ordered regex patterns."""
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            raw = m.group(1).replace(",", "").strip()
            try:
                return float(raw)
            except ValueError:
                continue
    return None


def parse_electricity_bill_text(raw_text: str) -> dict[str, Any]:
    """Parse key billing attributes from OCR or PDF text using resilient regex patterns."""
    cleaned = raw_text.replace("Rs.", "INR ").replace("₹", "INR ")

    units_kwh = _first_float(
        [
            r"(?:units\s*consumed|total\s*units|energy\s*consumed|consumption|billed\s*units)\s*[:=\-]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
            r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:kwh|units)\b",
        ],
        cleaned,
    )

    total_bill_inr = _first_float(
        [
            r"(?:total\s*(?:bill|amount|payable|due)|net\s*amount\s*payable|amount\s*payable|bill\s*amount)\s*[:=\-]?\s*(?:inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
            r"(?:grand\s*total|current\s*bill)\s*[:=\-]?\s*(?:inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        ],
        cleaned,
    )

    fixed_charges_inr = _first_float(
        [
            r"(?:fixed\s*charges?|demand\s*charges?|standing\s*charges?)\s*[:=\-]?\s*(?:inr)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        ],
        cleaned,
    )

    peak_units_kwh = _first_float(
        [
            r"(?:peak\s*(?:hours?|tod)?\s*(?:units|kwh|consumption))\s*[:=\-]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        ],
        cleaned,
    )

    max_demand_kva = _first_float(
        [
            r"(?:max(?:imum)?\s*demand|recorded\s*demand|md)\s*[:=\-]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:kva|kw)?",
        ],
        cleaned,
    )

    billing_days = _first_float(
        [
            r"(?:billing\s*days|no\.?\s*of\s*days|days)\s*[:=\-]?\s*([0-9]{2})",
        ],
        cleaned,
    )

    power_factor = _first_float(
        [
            r"(?:power\s*factor|pf)\s*[:=\-]?\s*(0\.[0-9]+|1\.0+)",
        ],
        cleaned,
    )

    # Extract consumer / building name if present
    consumer_match = re.search(
        r"(?:consumer\s*name|customer|account\s*name|building|block)\s*[:=\-]?\s*([A-Za-z0-9 &\-]{3,45})",
        cleaned,
        flags=re.IGNORECASE,
    )
    consumer_name = consumer_match.group(1).strip() if consumer_match else "Campus / Uploaded Meter"

    # Extract optional 3-to-6 month history if listed as "History kWh: 3200, 3450, 3600"
    hist_match = re.search(
        r"(?:history|previous\s*months|past\s*units)\s*[:=\-]?\s*([0-9,\s]+)",
        cleaned,
        flags=re.IGNORECASE,
    )
    history_kwh: list[float] = []
    if hist_match:
        nums = re.findall(r"\b[0-9]{3,6}\b", hist_match.group(1))
        history_kwh = [float(n) for n in nums[:12]]

    # Sensible defaults when partial OCR occurs so user can immediately review/adjust
    units_val = float(units_kwh) if units_kwh is not None else 4250.0
    if total_bill_inr is not None:
        bill_val = float(total_bill_inr)
    else:
        bill_val = round(units_val * DEFAULT_BASE_TARIFF_INR + (fixed_charges_inr or 1800.0), 2)

    fixed_val = float(fixed_charges_inr) if fixed_charges_inr is not None else round(bill_val * 0.12, 2)
    peak_val = float(peak_units_kwh) if peak_units_kwh is not None else round(units_val * 0.38, 1)
    days_val = int(billing_days) if billing_days is not None and 15 <= billing_days <= 65 else 30

    return {
        "consumer_name": consumer_name,
        "units_kwh": round(units_val, 1),
        "total_bill_inr": round(bill_val, 2),
        "fixed_charges_inr": round(fixed_val, 2),
        "peak_units_kwh": round(min(peak_val, units_val), 1),
        "max_demand_kva": round(float(max_demand_kva), 1) if max_demand_kva else round(units_val / (days_val * 10.5), 1),
        "power_factor": round(float(power_factor), 2) if power_factor else 0.92,
        "billing_days": days_val,
        "history_kwh": history_kwh,
        "ocr_found_units": units_kwh is not None,
        "ocr_found_amount": total_bill_inr is not None,
    }


def analyze_bill_and_predict_next(
    bill: dict[str, Any],
    extra_history_kwh: list[float] | None = None,
    ac_optimization_pct: float = 10.0,
    peak_shift_pct: float = 20.0,
    idle_cut_pct: float = 30.0,
) -> dict[str, Any]:
    """Analyze billing patterns and predict next-month unoptimized vs reduced bill."""
    units = max(10.0, float(bill["units_kwh"]))
    total_inr = max(50.0, float(bill["total_bill_inr"]))
    fixed_inr = max(0.0, float(bill.get("fixed_charges_inr", 0.0)))
    peak_units = max(0.0, min(units, float(bill.get("peak_units_kwh", units * 0.36))))
    days = max(15, int(bill.get("billing_days", 30)))
    pf = float(bill.get("power_factor", 0.92))

    energy_charge_inr = max(0.0, total_inr - fixed_inr)
    effective_rate = total_inr / units
    variable_rate = energy_charge_inr / units if energy_charge_inr > 0 else DEFAULT_BASE_TARIFF_INR
    daily_avg_kwh = units / days
    peak_share_pct = (peak_units / units) * 100.0
    fixed_share_pct = (fixed_inr / total_inr) * 100.0

    # Combine any bill-extracted history + user-provided history for trend modeling
    combined_hist = list(extra_history_kwh or bill.get("history_kwh") or [])
    if not combined_hist or combined_hist[-1] != units:
        combined_hist.append(units)

    if len(combined_hist) >= 3:
        # Fit closed-form Ridge trend model over monthly bill history (pure NumPy)
        x_idx = np.arange(len(combined_hist), dtype=float)
        X_mat = np.column_stack([np.ones_like(x_idx), x_idx])
        y_hist = np.asarray(combined_hist, dtype=float)
        reg = np.diag([0.0, 1.0])  # L2 penalty on slope only, not intercept
        weights = np.linalg.solve(X_mat.T @ X_mat + reg, X_mat.T @ y_hist)
        trend_pred = float(weights[0] + weights[1] * len(combined_hist))
        # Blend linear trend with recent baseline to prevent runaway extrapolation
        next_base_kwh = float(np.clip(0.55 * trend_pred + 0.45 * y_hist[-1], y_hist[-1] * 0.80, y_hist[-1] * 1.25))
        trend_method = f"Ridge Trend Regression on {len(combined_hist)} billing cycles"
    else:
        # Normalize to 30-day cycle + slight seasonal drift (+3% baseline if unoptimized)
        next_base_kwh = (units / days) * 30.0 * 1.03
        trend_method = "30-Day Normalized Load Projection (+3% unoptimized drift)"

    next_base_kwh = round(next_base_kwh, 1)
    next_base_bill_inr = round(fixed_inr + next_base_kwh * variable_rate, 2)

    # Pattern diagnostics
    patterns = []
    if peak_share_pct >= 35.0:
        patterns.append(
            f"High Peak-Hour Exposure ({peak_share_pct:.1f}% of units consumed during ToD peak windows)."
        )
    else:
        patterns.append(f"Moderate Peak-Hour Share ({peak_share_pct:.1f}% of total consumption).")

    if effective_rate > 8.5:
        patterns.append(
            f"Elevated Effective Tariff (₹{effective_rate:.2f}/kWh) — likely driven by peak surcharges or fixed/demand charges."
        )
    else:
        patterns.append(f"Effective Tariff is ₹{effective_rate:.2f}/kWh (variable energy rate ≈ ₹{variable_rate:.2f}/kWh).")

    if pf < 0.95:
        patterns.append(
            f"Power Factor ({pf:.2f}) is below 0.95 — capacitor bank tuning can avoid utility PF penalties."
        )
    if fixed_share_pct > 20.0:
        patterns.append(
            f"Fixed/Demand Charges form {fixed_share_pct:.1f}% of the bill — stagger heavy equipment startups to lower peak kVA."
        )

    # Compute estimated reduction levers
    hvac_save_kwh = next_base_kwh * 0.40 * (ac_optimization_pct / 100.0)
    idle_save_kwh = next_base_kwh * 0.18 * (idle_cut_pct / 100.0)
    peak_shifted_kwh = next_base_kwh * (peak_share_pct / 100.0) * (peak_shift_pct / 100.0)
    # Peak shift saves ~15% energy losses + ~22% tariff arbitrage on shifted units
    peak_efficiency_kwh = peak_shifted_kwh * 0.15

    total_saved_kwh = round(hvac_save_kwh + idle_save_kwh + peak_efficiency_kwh, 1)
    reduced_kwh = round(max(10.0, next_base_kwh - total_saved_kwh), 1)

    tariff_arbitrage_inr = peak_shifted_kwh * variable_rate * 0.22
    pf_bonus_inr = next_base_bill_inr * 0.025 if pf < 0.95 else 0.0
    reduced_bill_inr = round(
        max(fixed_inr, fixed_inr + reduced_kwh * variable_rate - tariff_arbitrage_inr - pf_bonus_inr),
        2,
    )
    saved_inr = round(max(0.0, next_base_bill_inr - reduced_bill_inr), 2)
    saved_pct = round((saved_inr / next_base_bill_inr * 100.0) if next_base_bill_inr > 0 else 0.0, 1)
    saved_co2_kg = round(total_saved_kwh * CO2_KG_PER_KWH, 1)

    recommendations = [
        f"Raise AC setpoints from 22°C to 24°C during occupied hours -> saves ~{hvac_save_kwh:.0f} kWh/month.",
        f"Shift {peak_shift_pct:.0f}% of flexible loads (pumps, EV/lab batch runs) out of peak hours -> saves ~₹{tariff_arbitrage_inr:.0f} via ToD tariff arbitrage.",
        f"Cut overnight standby/idle loads by {idle_cut_pct:.0f}% -> saves ~{idle_save_kwh:.0f} kWh/month.",
    ]
    if pf < 0.95:
        recommendations.append(
            f"Improve Power Factor from {pf:.2f} to >=0.98 -> saves ~₹{pf_bonus_inr:.0f}/month in demand penalties."
        )

    return {
        "diagnostics": {
            "effective_rate_inr": round(effective_rate, 2),
            "variable_rate_inr": round(variable_rate, 2),
            "daily_avg_kwh": round(daily_avg_kwh, 1),
            "peak_share_pct": round(peak_share_pct, 1),
            "fixed_share_pct": round(fixed_share_pct, 1),
            "patterns": patterns,
            "trend_method": trend_method,
        },
        "prediction": {
            "current_units_kwh": round(units, 1),
            "current_bill_inr": round(total_inr, 2),
            "next_unoptimized_kwh": next_base_kwh,
            "next_unoptimized_bill_inr": next_base_bill_inr,
            "next_reduced_kwh": reduced_kwh,
            "next_reduced_bill_inr": reduced_bill_inr,
            "estimated_saved_kwh": total_saved_kwh,
            "estimated_saved_inr": saved_inr,
            "estimated_saved_pct": saved_pct,
            "estimated_saved_co2_kg": saved_co2_kg,
            "history_series_kwh": combined_hist,
            "recommendations": recommendations,
        },
    }


def generate_demo_bill_image(sector: str = "Campus") -> bytes:
    """Create a realistic sample electricity bill PNG tailored to Household, Campus, or Industrial."""
    cfg = SECTOR_CONFIGS.get(sector, SECTOR_CONFIGS["Campus"])
    b = cfg["demo_bill"]
    img = Image.new("RGB", (900, 620), color=(250, 252, 255))
    draw = ImageDraw.Draw(img)

    energy_charges = round(max(0.0, b["total_bill_inr"] - b["fixed_charges_inr"]))
    hist_str = ", ".join(str(int(x)) for x in b["history_kwh"])
    bill_type = "DOMESTIC" if sector == "Household" else ("INDUSTRIAL HT" if sector == "Industrial" else "INSTITUTIONAL")

    lines = [
        ("ELECTRICITY SUPPLY BOARD — SMART METER BILLING", (40, 30)),
        (f"MONTHLY {bill_type} ELECTRICITY BILL ({sector.upper()})", (40, 65)),
        ("------------------------------------------------------------", (40, 95)),
        (f"Consumer Name: {b['consumer_name']}", (40, 125)),
        (f"Billing Period: Nov 2026   |   Billing Days: {b['billing_days']}", (40, 160)),
        (f"Units Consumed: {int(b['units_kwh'])} kWh", (40, 200)),
        (f"Peak Hours Units: {int(b['peak_units_kwh'])} kWh", (40, 235)),
        (f"Max Demand: {b['max_demand_kva']} kVA   |   Power Factor: {b['power_factor']}", (40, 270)),
        (f"Fixed Charges: INR {int(b['fixed_charges_inr'])}", (40, 305)),
        (f"Energy Charges: INR {int(energy_charges)}", (40, 340)),
        (f"Total Amount Payable: INR {int(b['total_bill_inr'])}", (40, 385)),
        ("------------------------------------------------------------", (40, 420)),
        (f"History kWh: {hist_str}", (40, 460)),
        ("Due Date: 28-12-2026", (40, 500)),
    ]

    for text, pos in lines:
        draw.text(pos, text, fill=(20, 35, 65))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
