"""After-hours (e.g., 2:00 AM) anomaly alerting and notification dispatcher.

Works across Household, Campus, and Industrial sectors: detects when lights,
HVAC, appliances, classrooms, labs, or plant equipment remain ON during
unoccupied night hours (22:00 - 05:30), dispatches immediate Turn-OFF alerts,
and supports Webhook and SMTP email notifications.
"""

from __future__ import annotations

import json
import smtplib
import urllib.error
import urllib.request
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ARTIFACTS_DIR, CO2_KG_PER_KWH, DEFAULT_BASE_TARIFF_INR, SECTOR_CONFIGS

AFTER_HOURS = {22, 23, 0, 1, 2, 3, 4, 5}
ALERT_LOG_PATH = ARTIFACTS_DIR / "alert_notifications_log.csv"


def get_night_zones_for_sector(sector: str = "Campus") -> dict[str, str]:
    """Return zone -> night description mapping for the selected sector."""
    cfg = SECTOR_CONFIGS.get(sector, SECTOR_CONFIGS["Campus"])
    return {z: info["night_desc"] for z, info in cfg["zones"].items()}


def detect_after_hours_alerts(
    test_preds_df: pd.DataFrame,
    base_tariff_inr: float = DEFAULT_BASE_TARIFF_INR,
    sector: str = "Campus",
) -> pd.DataFrame:
    """Identify unoccupied night-time (22:00-05:59) power-ON events for the active sector."""
    if test_preds_df is None or test_preds_df.empty:
        return pd.DataFrame()

    zone_map = get_night_zones_for_sector(sector)
    df = test_preds_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour

    after_mask = df["hour"].isin(AFTER_HOURS) & df["building"].isin(zone_map.keys())
    night_df = df[after_mask].copy()
    if night_df.empty:
        return pd.DataFrame()

    night_df["excess_kwh"] = (night_df["kwh"] - night_df["xgboost_pred"]).clip(lower=0.0)
    min_excess = 0.35 if sector == "Household" else 10.0
    triggered = night_df[
        (night_df["is_anomaly"]) | ((night_df["occupancy_ratio"] <= 0.20) & (night_df["excess_kwh"] >= min_excess))
    ].copy()

    if triggered.empty:
        return pd.DataFrame()

    triggered["zone_type"] = triggered["building"].map(zone_map)
    triggered["est_waste_inr"] = (triggered["excess_kwh"] * base_tariff_inr).round(1)
    triggered["est_waste_co2_kg"] = (triggered["excess_kwh"] * CO2_KG_PER_KWH).round(2)
    triggered["time_label"] = triggered["timestamp"].dt.strftime("%Y-%m-%d %I:%M %p")
    triggered["alert_message"] = triggered.apply(
        lambda r: (
            f"ALERT ({r['time_label']}): {r['building']} — {r['zone_type']} still ON "
            f"({r['kwh']:.2f} kWh vs {r['xgboost_pred']:.2f} kWh expected). "
            f"Please switch OFF immediately (saves ~{r['excess_kwh']:.2f} kWh / ₹{r['est_waste_inr']:.1f}/hr)."
        ),
        axis=1,
    )
    return triggered.sort_values("timestamp", ascending=False).reset_index(drop=True)


def create_simulated_2am_alert(
    building: str = "Academic Block A",
    hour: int = 2,
    observed_kwh: float = 82.5,
    expected_kwh: float = 31.0,
    base_tariff_inr: float = DEFAULT_BASE_TARIFF_INR,
    sector: str = "Campus",
) -> dict[str, Any]:
    """Create a realistic live 2:00 AM left-ON alert event for Household, Campus, or Industrial."""
    now_date = datetime.now().strftime("%Y-%m-%d")
    if hour == 0:
        ampm_hour = "12:00 AM"
    elif hour < 12:
        ampm_hour = f"{hour:02d}:00 AM"
    else:
        ampm_hour = f"{hour:02d}:00"

    zone_map = get_night_zones_for_sector(sector)
    zone = zone_map.get(building, "Lights & Equipment")
    excess = max(0.0, round(observed_kwh - expected_kwh, 2))
    est_inr = round(excess * base_tariff_inr, 1)
    est_co2 = round(excess * CO2_KG_PER_KWH, 2)

    return {
        "timestamp": f"{now_date} {hour:02d}:00:00",
        "time_label": f"{now_date} {ampm_hour}",
        "building": building,
        "zone_type": zone,
        "kwh": round(observed_kwh, 2),
        "xgboost_pred": round(expected_kwh, 2),
        "excess_kwh": excess,
        "est_waste_inr": est_inr,
        "est_waste_co2_kg": est_co2,
        "alert_message": (
            f"URGENT ALERT ({ampm_hour}): {building} ({zone}) is still ON during unoccupied hours! "
            f"Measured load: {observed_kwh:.2f} kWh (Expected standby: {expected_kwh:.2f} kWh). "
            f"Action Required: Turn OFF immediately "
            f"(saves ~{excess:.2f} kWh, ₹{est_inr:.1f}/hr, {est_co2:.2f} kg CO₂/hr)."
        ),
    }


def _append_alert_log(entry: dict[str, Any], log_path: Path = ALERT_LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([entry])
    if log_path.exists():
        existing = pd.read_csv(log_path)
        combined = pd.concat([row_df, existing], ignore_index=True).head(200)
    else:
        combined = row_df
    combined.to_csv(log_path, index=False)


def load_alert_log(log_path: Path = ALERT_LOG_PATH) -> pd.DataFrame:
    """Load persisted alert dispatch history."""
    if not log_path.exists():
        return pd.DataFrame(
            columns=["sent_at", "building", "channel", "recipient", "status", "message"]
        )
    return pd.read_csv(log_path)


def send_webhook_alert(webhook_url: str, alert: dict[str, Any]) -> tuple[bool, str]:
    """Send JSON notification payload to Slack/Discord/Teams/custom HTTP webhook."""
    payload = json.dumps(
        {
            "text": alert["alert_message"],
            "content": alert["alert_message"],
            "building": alert["building"],
            "zone": alert.get("zone_type", ""),
            "measured_kwh": alert.get("kwh", 0.0),
            "expected_kwh": alert.get("xgboost_pred", 0.0),
            "action": "TURN_OFF_UNUSED_LOADS",
            "timestamp": alert.get("time_label", ""),
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        webhook_url.strip(),
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "EnergyAlertBot/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return True, f"Webhook delivered (HTTP {resp.status})"
    except urllib.error.URLError as exc:
        return False, f"Webhook delivery failed: {exc}"
    except Exception as exc:
        return False, f"Webhook error: {exc}"


def send_email_alert(
    smtp_host: str,
    smtp_port: int,
    sender_email: str,
    sender_password: str,
    recipient_email: str,
    alert: dict[str, Any],
) -> tuple[bool, str]:
    """Send an SMTP email notification to the assigned caretaker / homeowner / supervisor."""
    msg = EmailMessage()
    msg["Subject"] = f"[ENERGY ALERT] {alert['building']} Left ON at {alert.get('time_label', 'Night')}"
    msg["From"] = sender_email.strip()
    msg["To"] = recipient_email.strip()
    msg.set_content(
        f"{alert['alert_message']}\n\n"
        f"Zone: {alert['building']} ({alert.get('zone_type', '')})\n"
        f"Measured Load: {alert.get('kwh', 0)} kWh\n"
        f"Expected Standby: {alert.get('xgboost_pred', 0)} kWh\n"
        f"Estimated Excess: {alert.get('excess_kwh', 0)} kWh/hr\n\n"
        "Please verify and switch off unused lights, HVAC, or equipment."
    )
    try:
        with smtplib.SMTP(smtp_host.strip(), int(smtp_port), timeout=10) as server:
            server.starttls()
            server.login(sender_email.strip(), sender_password)
            server.send_message(msg)
        return True, f"Email alert sent to {recipient_email.strip()}"
    except Exception as exc:
        return False, f"Email failed: {exc}"


def dispatch_alert_notification(
    alert: dict[str, Any],
    recipient_label: str = "Night Caretaker / Lab In-Charge",
    webhook_url: str = "",
    email_config: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Dispatch notification across configured channels and record every alert in the log."""
    sent_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results: list[dict[str, str]] = []

    in_app_entry = {
        "sent_at": sent_at,
        "building": alert["building"],
        "channel": "In-App Push & Caretaker Feed",
        "recipient": recipient_label,
        "status": "DELIVERED (Turn-OFF Alert Sent)",
        "message": alert["alert_message"],
    }
    _append_alert_log(in_app_entry)
    results.append({"channel": in_app_entry["channel"], "status": in_app_entry["status"]})

    if webhook_url.strip():
        ok, detail = send_webhook_alert(webhook_url, alert)
        wh_entry = {
            "sent_at": sent_at,
            "building": alert["building"],
            "channel": "Webhook (Slack/Discord/HTTP)",
            "recipient": webhook_url.strip()[:60],
            "status": "SENT" if ok else f"FAILED: {detail}",
            "message": alert["alert_message"],
        }
        _append_alert_log(wh_entry)
        results.append({"channel": wh_entry["channel"], "status": detail})

    if email_config and email_config.get("recipient_email") and email_config.get("sender_email") and email_config.get("sender_password"):
        ok, detail = send_email_alert(
            smtp_host=email_config.get("smtp_host", "smtp.gmail.com"),
            smtp_port=int(email_config.get("smtp_port", 587)),
            sender_email=email_config["sender_email"],
            sender_password=email_config["sender_password"],
            recipient_email=email_config["recipient_email"],
            alert=alert,
        )
        em_entry = {
            "sent_at": sent_at,
            "building": alert["building"],
            "channel": "Email (SMTP)",
            "recipient": email_config["recipient_email"],
            "status": "SENT" if ok else f"FAILED: {detail}",
            "message": alert["alert_message"],
        }
        _append_alert_log(em_entry)
        results.append({"channel": em_entry["channel"], "status": detail})

    return results
