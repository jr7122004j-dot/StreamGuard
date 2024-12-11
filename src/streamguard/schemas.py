"""Pydantic data contracts for transactions, predictions, and MLOps lifecycle."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
)


def classify_risk_tier(probability: float) -> Literal["low", "medium", "high"]:
    """Map a fraud probability in [0, 1] to a discrete risk tier."""
    if probability >= 0.75:
        return "high"
    if probability >= 0.35:
        return "medium"
    return "low"


class TransactionEvent(BaseModel):
    """Normalized transaction payload received from Kafka or HTTP."""

    transaction_id: str = Field(..., min_length=1, description="Unique transaction identifier")
    features: dict[str, float] = Field(
        ...,
        description="Numeric model features (e.g. V1..V28 and Amount)",
    )
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_feature_row(
        self,
        feature_columns: tuple[str, ...] = DEFAULT_FEATURE_COLUMNS,
    ) -> dict[str, float]:
        """Extract an ordered feature dictionary, defaulting missing keys to 0.0."""
        return {col: float(self.features.get(col, 0.0)) for col in feature_columns}


class RiskPrediction(BaseModel):
    """Model inference output for a single transaction."""

    transaction_id: str
    is_fraud: int = Field(..., ge=0, le=1)
    probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["low", "medium", "high"]
    processing_time_ms: float = Field(..., ge=0.0)
    model_version: str = "untracked"


class LabelFeedback(BaseModel):
    """Ground-truth fraud label submitted for a scored transaction."""

    transaction_id: str = Field(..., min_length=1)
    actual_label: int = Field(..., ge=0, le=1)


class RetrainResult(BaseModel):
    """Outcome of a model retraining and registry promotion attempt."""

    success: bool
    run_id: str | None = None
    model_version: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class HealthStatus(BaseModel):
    """Service health response."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    labeled_count: int = 0
