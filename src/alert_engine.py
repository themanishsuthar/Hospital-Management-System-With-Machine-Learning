"""
AI-Based Patient Load Prediction for Government Hospitals
Module: src/alert_engine.py (FR10)
Aligned with SRS Chapter 5.4 Class Diagram (AlertEngine).

Provides surge detection, threshold monitoring, multi-tier alert classification
(GREEN, YELLOW, ORANGE, RED), and actionable operational contingency messages.
"""

from typing import Any, Dict, List, Optional
import pandas as pd

from src.config import (
    ALERT_THRESHOLD_EMERGENCY_SURGE,
    ALERT_THRESHOLD_OPD_SURGE,
    ALERT_THRESHOLD_ORANGE_OCCUPANCY,
    ALERT_THRESHOLD_RED_OCCUPANCY,
    ALERT_THRESHOLD_YELLOW_OCCUPANCY,
)


class AlertEngine:
    """
    Evaluates hospital operational metrics and forecasted patient loads against
    safety thresholds, generating 4-tier risk alerts (GREEN, YELLOW, ORANGE, RED)
    with clear messages and contingency recommendations.
    """

    def __init__(
        self,
        yellow_occupancy_threshold: float = ALERT_THRESHOLD_YELLOW_OCCUPANCY,
        orange_occupancy_threshold: float = ALERT_THRESHOLD_ORANGE_OCCUPANCY,
        red_occupancy_threshold: float = ALERT_THRESHOLD_RED_OCCUPANCY,
        opd_surge_volume: float = ALERT_THRESHOLD_OPD_SURGE,
        emergency_surge_volume: float = ALERT_THRESHOLD_EMERGENCY_SURGE,
    ):
        if not (0 <= yellow_occupancy_threshold <= orange_occupancy_threshold <= red_occupancy_threshold <= 100):
            raise ValueError(
                "Occupancy thresholds must satisfy 0 <= yellow <= orange <= red <= 100."
            )
        if opd_surge_volume <= 0 or emergency_surge_volume <= 0:
            raise ValueError("Surge volume thresholds must be strictly positive.")

        self.yellow_occ = float(yellow_occupancy_threshold)
        self.orange_occ = float(orange_occupancy_threshold)
        self.red_occ = float(red_occupancy_threshold)
        self.opd_surge = float(opd_surge_volume)
        self.emg_surge = float(emergency_surge_volume)

    def evaluate_alert(
        self,
        resource_metrics: Dict[str, Any],
        thresholds: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Determines alert severity tier, reasons, and recommendations for a single day.
        Supports optional runtime threshold overrides via `thresholds`.
        """
        red_occ = float(thresholds.get("red_occupancy", self.red_occ)) if thresholds else self.red_occ
        orange_occ = float(thresholds.get("orange_occupancy", self.orange_occ)) if thresholds else self.orange_occ
        yellow_occ = float(thresholds.get("yellow_occupancy", self.yellow_occ)) if thresholds else self.yellow_occ
        opd_surge = float(thresholds.get("opd_surge", self.opd_surge)) if thresholds else self.opd_surge
        emg_surge = float(thresholds.get("emergency_surge", self.emg_surge)) if thresholds else self.emg_surge

        occ_rate = float(
            resource_metrics.get(
                "estimated_occupancy_rate_pct",
                resource_metrics.get("occupancy_rate_pct", 0.0),
            )
        )
        pred_opd = float(
            resource_metrics.get(
                "predicted_opd",
                resource_metrics.get("pred_opd", 0.0),
            )
        )
        pred_emg = float(
            resource_metrics.get(
                "predicted_emergency",
                resource_metrics.get("pred_emergency", 0.0),
            )
        )
        doctor_deficit = int(
            resource_metrics.get(
                "estimated_doctor_deficit",
                resource_metrics.get("doctor_deficit", 0),
            )
        )

        alert_level = "GREEN"
        status_title = "Normal Operations"
        badge_color = "#27ae60"
        reasons: List[str] = []
        action_recommendations: List[str] = []

        # Critical (RED)
        if occ_rate >= red_occ or (pred_opd > opd_surge and pred_emg > emg_surge):
            alert_level = "RED"
            status_title = "CRITICAL SURGE ALERT (Code Red)"
            badge_color = "#c0392b"
            if occ_rate >= red_occ:
                reasons.append(f"Bed occupancy ({occ_rate}%) exceeds critical threshold ({red_occ}%).")
            if pred_opd > opd_surge:
                reasons.append(f"OPD volume ({pred_opd:.0f}) exceeds extreme surge capacity ({opd_surge:.0f}).")
            if pred_emg > emg_surge:
                reasons.append(f"Emergency inflow ({pred_emg:.0f}) exceeds acute threshold ({emg_surge:.0f}).")

            action_recommendations = [
                "Activate Emergency Hospital Surge Plan & Incident Management Team.",
                "Halt all non-urgent elective surgeries and elective admissions immediately.",
                "Deploy on-call and senior resident reserve medical staff to Emergency & Triage.",
                "Open step-down surge beds / transit observation units.",
                "Coordinate patient diversion / mutual aid with nearby secondary hospitals.",
            ]

        # High Alert (ORANGE)
        elif occ_rate >= orange_occ or pred_opd >= opd_surge or pred_emg >= emg_surge:
            alert_level = "ORANGE"
            status_title = "High Surge Warning (Code Orange)"
            badge_color = "#e67e22"
            if occ_rate >= orange_occ:
                reasons.append(f"Bed occupancy ({occ_rate}%) in high warning zone ({orange_occ}%-{red_occ}%).")
            if pred_opd >= opd_surge:
                reasons.append(f"Projected OPD patient load ({pred_opd:.0f}) approaches peak ceiling ({opd_surge:.0f}).")
            if pred_emg >= emg_surge:
                reasons.append(f"Emergency volume ({pred_emg:.0f}) approaching acute capacity limit ({emg_surge:.0f}).")

            action_recommendations = [
                "Expedite planned discharge rounds before 11:00 AM to free ward beds.",
                "Pre-allocate triage nursing staff to rapid-assessment cubicles.",
                "Alert clinical pharmacy for fast-track distribution of emergency drug kits.",
                "Brief department heads regarding impending bed pressure.",
            ]

        # Moderate Advisory (YELLOW)
        elif occ_rate >= yellow_occ or doctor_deficit > 0:
            alert_level = "YELLOW"
            status_title = "Elevated Inflow Advisory (Code Yellow)"
            badge_color = "#f39c12"
            if occ_rate >= yellow_occ:
                reasons.append(f"Bed occupancy ({occ_rate}%) elevated above {yellow_occ}% baseline.")
            if doctor_deficit > 0:
                reasons.append(f"Staffing deficit: shortage of {doctor_deficit} scheduled doctors.")

            action_recommendations = [
                "Monitor OPD queue lengths at central registration counters.",
                "Ensure auxiliary OPD counters are staffed and active.",
                "Verify stock levels for IV fluids, oxygen cylinders, and diagnostic kits.",
            ]

        # Normal Operations (GREEN)
        else:
            reasons.append(f"Bed occupancy is healthy at {occ_rate}%.")
            reasons.append("Staffing and clinical capacity are balanced.")
            action_recommendations = [
                "Routine operational protocols in effect.",
                "Maintain standard preventive maintenance and supply replenishment schedules.",
            ]

        return {
            "alert_level": alert_level,
            "status_title": status_title,
            "badge_color": badge_color,
            "occupancy_rate_pct": occ_rate,
            "reasons": reasons,
            "message": " ".join(reasons),
            "action_recommendations": action_recommendations,
        }

    def evaluate_schedule(
        self,
        schedule_df: pd.DataFrame,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Evaluates a multi-day forecast or resource-estimate DataFrame and returns
        a structured alerts DataFrame with severity levels and messages.
        """
        if schedule_df.empty:
            raise ValueError("Input DataFrame is empty; cannot evaluate alerts.")

        records: List[Dict[str, Any]] = []
        for _, row in schedule_df.iterrows():
            alert = self.evaluate_alert(row.to_dict(), thresholds=thresholds)
            entry: Dict[str, Any] = {}
            if "date" in schedule_df.columns:
                entry["date"] = row["date"]
            entry.update({
                "alert_level": alert["alert_level"],
                "status_title": alert["status_title"],
                "badge_color": alert["badge_color"],
                "occupancy_rate_pct": alert["occupancy_rate_pct"],
                "message": alert["message"],
                "recommended_actions": "; ".join(alert["action_recommendations"]),
            })
            records.append(entry)

        return pd.DataFrame(records)


# Backward-compatible alias for existing UI callers
HospitalSurgeAlertEngine = AlertEngine
