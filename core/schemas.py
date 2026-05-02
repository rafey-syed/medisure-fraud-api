from pydantic import BaseModel, Field
from typing import List, Optional

class ValidationInfo(BaseModel):
    compatible: bool = Field(default=True)
    issuesCount: int = Field(default=0)

class MetaInfo(BaseModel):
    procedureCount: int = Field(default=1)
    diagnosisCount: int = Field(default=1)
    createdAt: Optional[str] = None
    appointmentLinked: bool = Field(default=True)
    appointmentStatus: Optional[str] = None
    daysSinceAppointment: int = Field(default=0)
    patientAccountAgeDays: int = Field(default=300)
    doctorAccountAgeDays: int = Field(default=300)
    patientPreviousClaims: int = Field(default=1)
    doctorPreviousClaims: int = Field(default=1)
    doctorSpecialization: Optional[str] = None

class FraudScoreRequest(BaseModel):
    claimId: Optional[str] = None
    patientId: Optional[str] = None
    doctorId: Optional[str] = None
    totalClaimAmount: float = Field(default=0.0)
    icdCodes: List[str] = Field(default_factory=list)
    cptCodes: List[str] = Field(default_factory=list)
    validation: Optional[ValidationInfo] = None
    meta: Optional[MetaInfo] = None

class FeatureContribution(BaseModel):
    feature: str
    impact: float
    description: str

class FraudScoreResponse(BaseModel):
    fraud_score: float
    risk_level: str
    flag: bool
    top_reasons: List[str]
    model_version: str
    
    # Optional explicitly requested metrics
    model_type: Optional[str] = None
    warning: Optional[str] = None
    feature_contributions: Optional[List[FeatureContribution]] = None
    post_model_flags: Optional[List[str]] = None
