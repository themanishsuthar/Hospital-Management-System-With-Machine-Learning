"""
AI-Based Patient Load Prediction for Government Hospitals
Module: src/resource_planner.py (FR9)
Aligned with SRS Chapter 5.4 Class Diagram (ResourcePlanner).

Calculates clinical resource estimates—doctors, nursing staff, bed occupancy projections,
and medicine/consumable demand—from forecasted OPD and Emergency patient loads.
All outputs are explicitly labelled as planning estimates (not clinical diagnosis or triage).
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_AVG_LENGTH_OF_STAY_DAYS,
    DEFAULT_EMERGENCY_ADMISSION_RATE,
    DEFAULT_EMERGENCY_MEDICINE_UNITS_PER_PATIENT,
    DEFAULT_MEDICINE_BASELINE_UNITS,
    DEFAULT_NURSES_PER_EMERGENCY_BED,
    DEFAULT_NURSES_PER_OCCUPIED_BED,
    DEFAULT_OPD_ADMISSION_RATE,
    DEFAULT_OPD_MEDICINE_UNITS_PER_PATIENT,
    DEFAULT_PATIENTS_PER_EMERGENCY_DOCTOR,
    DEFAULT_PATIENTS_PER_OPD_DOCTOR,
    DEFAULT_TOTAL_SANCTIONED_BEDS,
)

ESTIMATE_DISCLAIMER = (
    "Estimate only (based on IPHS planning ratios); "
    "not for clinical diagnosis or patient-level triage."
)


class ResourcePlanner:
    """
    Translates predicted OPD and Emergency patient loads into hospital resource estimates:
    - Estimated Doctors (OPD and Emergency shifts)
    - Estimated Nursing Staff
    - Estimated Bed Occupancy and Admission Projections
    - Estimated Medicine & Consumable Units / Demand Index
    """

    def __init__(
        self,
        opd_patients_per_doctor: float = DEFAULT_PATIENTS_PER_OPD_DOCTOR,
        emergency_patients_per_doctor: float = DEFAULT_PATIENTS_PER_EMERGENCY_DOCTOR,
        nurses_per_occupied_bed: float = DEFAULT_NURSES_PER_OCCUPIED_BED,
        nurses_per_emergency_bed: float = DEFAULT_NURSES_PER_EMERGENCY_BED,
        opd_admission_rate: float = DEFAULT_OPD_ADMISSION_RATE,
        emergency_admission_rate: float = DEFAULT_EMERGENCY_ADMISSION_RATE,
        avg_length_of_stay_days: float = DEFAULT_AVG_LENGTH_OF_STAY_DAYS,
        opd_medicine_units_per_patient: float = DEFAULT_OPD_MEDICINE_UNITS_PER_PATIENT,
        emergency_medicine_units_per_patient: float = DEFAULT_EMERGENCY_MEDICINE_UNITS_PER_PATIENT,
        medicine_baseline_units: float = DEFAULT_MEDICINE_BASELINE_UNITS,
    ):
        if opd_patients_per_doctor <= 0 or emergency_patients_per_doctor <= 0:
            raise ValueError("Patients-per-doctor ratios must be strictly positive.")
        if avg_length_of_stay_days <= 0:
            raise ValueError("Average length of stay must be strictly positive.")

        self.opd_ratio = float(opd_patients_per_doctor)
        self.emg_ratio = float(emergency_patients_per_doctor)
        self.nurse_ward_ratio = float(nurses_per_occupied_bed)
        self.nurse_emg_ratio = float(nurses_per_emergency_bed)
        self.opd_adm_rate = float(opd_admission_rate)
        self.emg_adm_rate = float(emergency_admission_rate)
        self.alos = float(avg_length_of_stay_days)
        self.opd_med_units = float(opd_medicine_units_per_patient)
        self.emg_med_units = float(emergency_medicine_units_per_patient)
        self.med_baseline = float(medicine_baseline_units)

    def estimate_daily_resources(
        self,
        predicted_opd: float,
        predicted_emergency: float,
        total_sanctioned_beds: int = DEFAULT_TOTAL_SANCTIONED_BEDS,
        current_occupied_beds: Optional[int] = None,
        available_doctors: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Calculates daily resource estimates for a single predicted patient load pair.
        """
        pred_opd = max(0.0, float(predicted_opd))
        pred_emg = max(0.0, float(predicted_emergency))
        total_load = pred_opd + pred_emg
        sanctioned_beds = max(1, int(total_sanctioned_beds))

        # 1. Estimated Doctor Staffing
        estimated_opd_doctors = int(np.ceil(pred_opd / self.opd_ratio))
        estimated_emg_doctors = int(np.ceil(pred_emg / self.emg_ratio))
        estimated_total_doctors = estimated_opd_doctors + estimated_emg_doctors

        estimated_doctor_deficit = 0
        if available_doctors is not None:
            estimated_doctor_deficit = max(0, estimated_total_doctors - int(available_doctors))

        # 2. Estimated Admissions
        estimated_new_admissions = int(np.round(
            (pred_opd * self.opd_adm_rate) + (pred_emg * self.emg_adm_rate)
        ))

        # 3. Estimated Bed Occupancy (Little's Law steady-state or dynamic delta)
        if current_occupied_beds is not None:
            cur_beds = max(0, int(current_occupied_beds))
            estimated_occupied_beds = min(
                sanctioned_beds,
                max(0, int(cur_beds + estimated_new_admissions - (cur_beds / self.alos))),
            )
        else:
            estimated_occupied_beds = min(
                sanctioned_beds,
                int(np.round(estimated_new_admissions * self.alos)),
            )

        estimated_occupancy_pct = round((estimated_occupied_beds / sanctioned_beds) * 100.0, 1)
        estimated_available_beds = max(0, sanctioned_beds - estimated_occupied_beds)

        # 4. Estimated Nursing Staff
        estimated_ward_nurses = int(np.ceil(estimated_occupied_beds * self.nurse_ward_ratio))
        estimated_emg_nurses = int(np.ceil(pred_emg * 0.15 * self.nurse_emg_ratio))
        estimated_total_nurses = estimated_ward_nurses + estimated_emg_nurses

        # 5. Estimated Medicine & Consumable Demand
        estimated_medicine_units = round(
            (pred_opd * self.opd_med_units) + (pred_emg * self.emg_med_units), 1
        )
        medicine_demand_index = round((estimated_medicine_units / max(1.0, self.med_baseline)) * 100.0, 1)

        return {
            "predicted_opd": round(pred_opd, 1),
            "predicted_emergency": round(pred_emg, 1),
            "predicted_total_load": round(total_load, 1),
            "estimated_admissions": estimated_new_admissions,
            "estimated_occupied_beds": estimated_occupied_beds,
            "estimated_available_beds": estimated_available_beds,
            "estimated_occupancy_rate_pct": estimated_occupancy_pct,
            "total_sanctioned_beds": sanctioned_beds,
            "estimated_opd_doctors": estimated_opd_doctors,
            "estimated_emergency_doctors": estimated_emg_doctors,
            "estimated_total_doctors": estimated_total_doctors,
            "estimated_doctor_deficit": estimated_doctor_deficit,
            "estimated_total_nurses": estimated_total_nurses,
            "estimated_medicine_units": estimated_medicine_units,
            "estimated_medicine_demand_index": medicine_demand_index,
            "is_estimate": True,
            "estimate_note": ESTIMATE_DISCLAIMER,
        }

    def estimate_from_forecast(
        self,
        forecast_df: pd.DataFrame,
        total_sanctioned_beds: int = DEFAULT_TOTAL_SANCTIONED_BEDS,
        available_doctors: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Processes a multi-day forecast DataFrame (with 'predicted_opd'/'predicted_emergency'
        or 'pred_opd'/'pred_emergency') and returns a DataFrame of daily resource estimates.
        """
        if forecast_df.empty:
            raise ValueError("Forecast DataFrame is empty; cannot compute resource estimates.")

        df = forecast_df.copy().reset_index(drop=True)
        opd_col = "predicted_opd" if "predicted_opd" in df.columns else "pred_opd"
        emg_col = "predicted_emergency" if "predicted_emergency" in df.columns else "pred_emergency"

        if opd_col not in df.columns or emg_col not in df.columns:
            raise ValueError(
                "Forecast DataFrame must contain ('predicted_opd', 'predicted_emergency') "
                "or ('pred_opd', 'pred_emergency') columns."
            )

        results = []
        for _, row in df.iterrows():
            res = self.estimate_daily_resources(
                predicted_opd=row[opd_col],
                predicted_emergency=row[emg_col],
                total_sanctioned_beds=total_sanctioned_beds,
                available_doctors=available_doctors,
            )
            if "date" in df.columns:
                res["date"] = row["date"]
            results.append(res)

        res_df = pd.DataFrame(results)
        if "date" in res_df.columns:
            cols = ["date"] + [c for c in res_df.columns if c != "date"]
            res_df = res_df[cols]
        return res_df

    def generate_forecast_schedule(
        self,
        forecast_df: pd.DataFrame,
        total_sanctioned_beds: int = DEFAULT_TOTAL_SANCTIONED_BEDS,
        available_doctors: Optional[int] = None,
    ) -> pd.DataFrame:
        """Alias for estimate_from_forecast preserving backward compatibility with UI callers."""
        return self.estimate_from_forecast(
            forecast_df=forecast_df,
            total_sanctioned_beds=total_sanctioned_beds,
            available_doctors=available_doctors,
        )


# Backward-compatible alias for existing UI references
HospitalResourcePlanner = ResourcePlanner
