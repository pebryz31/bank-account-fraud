import json
import os
import secrets
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn  # noqa: F401 - required for joblib unpickling of sklearn pipeline
from fastapi import Depends, FastAPI, HTTPException, Query, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "fraud_hgb.joblib"))
META_PATH = Path(os.getenv("META_PATH", BASE_DIR / "models" / "model_meta.json"))
API_KEY = os.getenv("API_KEY", "sumopod-mlops-week3-key")

with open(META_PATH, "r", encoding="utf-8") as f:
    META = json.load(f)

MODEL = joblib.load(MODEL_PATH)
FEATURE_COLS = META["feature_cols"]
DEFAULTS = META["defaults"]
DEFAULT_THRESHOLD = float(META["threshold"])

SENTINEL_NEG1_COLS = {
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
}

api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> str:
    """Validate static x-api-key header using constant-time comparison."""
    if not api_key or not secrets.compare_digest(api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing x-api-key header",
        )
    return api_key


class PredictRequest(BaseModel):
    """Input features for BAF fraud prediction (6 mandatory + 23 optional)."""

    # Mandatory core applicant & risk features
    income: float = Field(..., ge=0.1, le=0.9, description="Annual income decile (0.1 - 0.9) [MANDATORY]")
    name_email_similarity: float = Field(..., ge=0.0, le=1.0, description="Name-email similarity (0 - 1) [MANDATORY]")
    customer_age: int = Field(..., ge=10, le=90, description="Applicant age in decades (10 - 90) [MANDATORY]")
    credit_risk_score: int = Field(..., description="Internal credit risk score [MANDATORY]")
    proposed_credit_limit: float = Field(..., ge=200.0, le=2000.0, description="Proposed credit limit [MANDATORY]")
    device_os: Literal["windows", "linux", "macintosh", "x11", "other"] = Field(..., description="Device OS [MANDATORY]")

    # Optional features (auto-filled with training medians/modes if omitted)
    prev_address_months_count: Optional[float] = Field(None, description="Months at previous address (-1/null = missing)")
    current_address_months_count: Optional[float] = Field(None, description="Months at current address (-1/null = missing)")
    days_since_request: Optional[float] = Field(None, ge=0.0, description="Days since application")
    intended_balcon_amount: Optional[float] = Field(None, description="Initial transferred amount (negative/null = missing)")
    payment_type: Optional[Literal["AA", "AB", "AC", "AD", "AE"]] = Field(None, description="Payment plan type")
    zip_count_4w: Optional[int] = Field(None, ge=1, description="Applications in same ZIP in last 4 weeks")
    velocity_6h: Optional[float] = Field(None, description="Application velocity in last 6h")
    velocity_24h: Optional[float] = Field(None, description="Application velocity in last 24h")
    velocity_4w: Optional[float] = Field(None, description="Application velocity in last 4w")
    bank_branch_count_8w: Optional[int] = Field(None, ge=0, description="Branch queries in last 8 weeks")
    date_of_birth_distinct_emails_4w: Optional[int] = Field(None, ge=0, description="Distinct emails for DOB in 4w")
    employment_status: Optional[Literal["CA", "CB", "CC", "CD", "CE", "CF", "CG"]] = Field(None, description="Employment status")
    email_is_free: Optional[int] = Field(None, ge=0, le=1, description="1 if free email provider")
    housing_status: Optional[Literal["BA", "BB", "BC", "BD", "BE", "BF", "BG"]] = Field(None, description="Housing status")
    phone_home_valid: Optional[int] = Field(None, ge=0, le=1, description="1 if home phone valid")
    phone_mobile_valid: Optional[int] = Field(None, ge=0, le=1, description="1 if mobile phone valid")
    bank_months_count: Optional[float] = Field(None, description="Previous bank account age in months (-1/null = missing)")
    has_other_cards: Optional[int] = Field(None, ge=0, le=1, description="1 if applicant has other cards")
    foreign_request: Optional[int] = Field(None, ge=0, le=1, description="1 if foreign origin")
    source: Optional[Literal["INTERNET", "TELEAPP"]] = Field(None, description="Application source channel")
    session_length_in_minutes: Optional[float] = Field(None, description="Session length in minutes (-1/null = missing)")
    keep_alive_session: Optional[int] = Field(None, ge=0, le=1, description="Keep alive session option")
    device_distinct_emails_8w: Optional[float] = Field(None, description="Distinct emails on device in 8w (-1/null = missing)")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                META["sample_low_risk"],
                META["sample_high_risk"],
            ]
        }
    )


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    fraud_score: float
    is_fraud: bool
    threshold: float


app = FastAPI(
    title="Bank Account Fraud Detection API (Case A)",
    description=(
        "Backend service MLOps Minggu ke-3 untuk deteksi penipuan pembukaan rekening bank (BAF Base, Month 0-3). "
        "Memuat model `HistGradientBoostingClassifier` (.joblib), menerima fitur pengajuan (6 mandatory + 23 optional), "
        "dan dilindungi header statis `x-api-key`."
    ),
    version="1.0.0",
)


@app.get("/", tags=["Info"])
def root():
    return {
        "service": "Bank Account Fraud Detection API",
        "model_name": META["model_name"],
        "model_version": META["model_version"],
        "swagger_docs": "/docs",
        "health_check": "/health",
        "predict_endpoint": "/predict",
        "auth_header": "x-api-key",
    }


@app.get("/health", tags=["Info"])
def health():
    return {
        "status": "ok",
        "model_name": META["model_name"],
        "model_version": META["model_version"],
        "sklearn_version": sklearn.__version__,
        "num_features": len(FEATURE_COLS),
        "default_threshold_at_5fpr": DEFAULT_THRESHOLD,
        "val_tpr_at_5fpr": META["metrics_val"]["tpr_at_5fpr"],
    }


def _prepare_dataframe(payload: PredictRequest) -> pd.DataFrame:
    raw = payload.model_dump()
    row = {}
    for col in FEATURE_COLS:
        val = raw.get(col)
        if val is None:
            val = DEFAULTS[col]
        if col in SENTINEL_NEG1_COLS and isinstance(val, (int, float)) and val == -1:
            val = np.nan
        elif col == "intended_balcon_amount" and isinstance(val, (int, float)) and val < 0:
            val = np.nan
        row[col] = val
    return pd.DataFrame([row], columns=FEATURE_COLS)


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(
    payload: PredictRequest,
    threshold: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional custom decision threshold (defaults to optimal validation threshold at FPR <= 5%).",
    ),
    _api_key: str = Depends(verify_api_key),
):
    used_threshold = float(threshold) if threshold is not None else DEFAULT_THRESHOLD
    features_df = _prepare_dataframe(payload)
    fraud_score = float(MODEL.predict_proba(features_df)[0, 1])
    return PredictResponse(
        model_name=META["model_name"],
        model_version=META["model_version"],
        fraud_score=fraud_score,
        is_fraud=bool(fraud_score >= used_threshold),
        threshold=used_threshold,
    )
