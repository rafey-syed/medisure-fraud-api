import os
import json
import pandas as pd
import numpy as np
from .schemas import FraudScoreRequest

# Read model version from saved metadata at import time
_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
try:
    with open(os.path.join(_MODEL_DIR, "best_model_name.json"), "r") as _f:
        _FALLBACK_VERSION = json.load(_f).get("version", "unknown")
except Exception:
    _FALLBACK_VERSION = "unknown"

MODEL_DIR = _MODEL_DIR
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

try:
    with open(FEATURE_COLS_PATH, "r") as f:
        FEATURE_NAMES = json.load(f)
except Exception:
    FEATURE_NAMES = [
        "totalClaimAmount", "procedureCount", "diagnosisCount",
        "daysSinceAppointment", "patientPreviousClaims", "doctorPreviousClaims",
        "amountPerProcedure", "diagnosisProcedureRatio"
    ]

# Reason dictionary mapping features to human-readable explanations
REASON_MAP = {
    "totalClaimAmount": "Claim amount is higher than patterns seen in lower-risk claims",
    "procedureCount": "Multiple procedures were concurrently billed in this claim",
    "diagnosisCount": "High volume of diagnosis codes submitted",
    "daysSinceAppointment": "Unusual time gap between appointment and billing date",
    "patientPreviousClaims": "Patient has elevated historical claim frequency",
    "doctorPreviousClaims": "Doctor has unusually high prior claim volume",
    "amountPerProcedure": "Amount billed per procedure is higher than typical patterns",
    "diagnosisProcedureRatio": "Ratio of diagnoses to procedures is unusual"
}

def extract_features(req: FraudScoreRequest) -> pd.DataFrame:
    """Maps JSON payload fields to the trained feature matrix."""
    proc_count = req.meta.procedureCount if req.meta else 1
    diag_count = req.meta.diagnosisCount if req.meta else 1
    safe_proc = max(proc_count, 1)

    row = {
        "totalClaimAmount": req.totalClaimAmount,
        "procedureCount": proc_count,
        "diagnosisCount": diag_count,
        "daysSinceAppointment": req.meta.daysSinceAppointment if req.meta else 0,
        "patientPreviousClaims": req.meta.patientPreviousClaims if req.meta else 1,
        "doctorPreviousClaims": req.meta.doctorPreviousClaims if req.meta else 1,
        "amountPerProcedure": req.totalClaimAmount / safe_proc,
        "diagnosisProcedureRatio": diag_count / safe_proc
    }
    data = {feat: [row.get(feat, 0)] for feat in FEATURE_NAMES}
    return pd.DataFrame(data, columns=FEATURE_NAMES)

def get_risk_level(score: float) -> str:
    if score >= 0.70: return "high"
    if score >= 0.40: return "medium"
    return "low"

def process_fraud_inference(req: FraudScoreRequest, ml_score: float, model_version: str, contributions: list) -> dict:
    """
    Builds the final response dictionary.
    - fraud_score: raw ML probability only (no rule adjustments).
    - risk_level: threshold bucket from fraud_score only.
    - flag: final UI attention trigger (ML threshold + post-model rule count).
    - top_reasons: merged user-facing list of ML explanations + backend warnings (capped at 5).
    """

    # 1. Generate SHAP-based model reasons
    raw_shap_reasons = []
    for c in contributions:
        if c['impact'] > 0.01:
            clean_reason = REASON_MAP.get(c['feature'], f"Elevated risk signal from {c['feature']}")
            raw_shap_reasons.append(clean_reason)

    if not raw_shap_reasons:
        raw_shap_reasons.append("Claim aligns with standard historical provider profiles.")

    # 2. Post-model business rule evaluation
    backend_flags = []

    if req.validation:
        if not req.validation.compatible:
            backend_flags.append("Validation issues were detected in diagnosis/procedure coding")
        if req.validation.issuesCount > 0:
            backend_flags.append(f"{req.validation.issuesCount} validation discrepancies flagged in claim format")

    if req.meta and not req.meta.appointmentLinked:
        backend_flags.append("No linked appointment was found for this claim")

    final_score = round(float(ml_score), 4)
    flag_triggered = final_score >= 0.70

    # Borderline + multiple backend violations triggers flag
    if len(backend_flags) >= 2 and final_score >= 0.60:
        flag_triggered = True

    # Merge ML reasons and backend flags for user-facing list, deduplicate, cap at 5
    combined_reasons = raw_shap_reasons + backend_flags
    seen = set()
    unique_reasons = []
    for r in combined_reasons:
        if r not in seen:
            seen.add(r)
            unique_reasons.append(r)
    safe_top_reasons = unique_reasons[:5]

    return {
        "fraud_score": final_score,
        "risk_level": get_risk_level(final_score),
        "flag": flag_triggered,
        "top_reasons": safe_top_reasons,
        "model_version": model_version,
        "model_type": "XGBoost (Calibrated)",
        "warning": "Score reflects suspicious claim likelihood under provider-level weak supervision. Not a definitive fraud determination.",
        "feature_contributions": contributions,
        "post_model_flags": backend_flags
    }

def system_failure_fallback(req: FraudScoreRequest):
    """
    Called when the ML model fails to load (missing artifacts) or on unexpected errors.
    Returns a static low-risk baseline (score=0.15) to maintain schema compatibility.
    """
    return process_fraud_inference(req, ml_score=0.15, model_version=_FALLBACK_VERSION, contributions=[])
