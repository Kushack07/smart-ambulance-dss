
from pydantic import BaseModel, Field

class VitalsInput(BaseModel):
    hr: float = Field(..., description="Heart Rate (bpm)", ge=0, le=300)
    spo2: float = Field(..., description="Oxygen Saturation (%)", ge=0, le=100)
    bp_sys: float = Field(..., description="Systolic Blood Pressure (mmHg)", ge=0)
    bp_dia: float = Field(..., description="Diastolic Blood Pressure (mmHg)", ge=0)
    motion: float = Field(..., description="Motion index (0-1)", ge=0, le=1)

class RiskResponse(BaseModel):
    risk_score: float = Field(..., description="Aggregated Risk Score (0-100)")
    is_anomaly: bool = Field(..., description="True if physiological anomaly detected")
    artifact_confidence: float = Field(..., description="Confidence that signal is an artifact (0-1)")
    reasons: list[str] = Field(default=[], description="List of reasons for high risk or artifact")
