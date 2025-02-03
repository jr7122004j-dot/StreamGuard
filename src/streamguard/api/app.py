"""FastAPI service for real-time risk scoring, feedback labeling, and model hot-swapping."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from streamguard.config import Settings, get_settings
from streamguard.ml.predictor import RiskPredictor, XGBoostRiskPredictor
from streamguard.ml.trainer import RetrainingPipeline
from streamguard.schemas import (
    HealthStatus,
    LabelFeedback,
    RetrainResult,
    RiskPrediction,
    TransactionEvent,
)
from streamguard.storage.db import PostgresTransactionRepository, TransactionRepository

logger = logging.getLogger(__name__)


@dataclass
class _ServiceState:
    settings: Settings
    repository: TransactionRepository
    predictor: RiskPredictor
    retrainer: RetrainingPipeline
    owns_repository: bool


def create_app(
    settings: Settings | None = None,
    repository: TransactionRepository | None = None,
    predictor: RiskPredictor | None = None,
) -> FastAPI:
    """Create and configure the StreamGuard FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        owns_repo = repository is None
        repo = repository or PostgresTransactionRepository(cfg)
        pred = predictor or XGBoostRiskPredictor(cfg)
        retrainer = RetrainingPipeline(repository=repo, settings=cfg)
        application.state.sg = _ServiceState(
            settings=cfg,
            repository=repo,
            predictor=pred,
            retrainer=retrainer,
            owns_repository=owns_repo,
        )
        try:
            yield
        finally:
            if owns_repo:
                repo.close()

    application = FastAPI(
        title="StreamGuard Risk Scoring API",
        version="0.1.0",
        description="Real-time transaction risk scoring and automated MLOps lifecycle API.",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthStatus)
    def health() -> HealthStatus:
        state: _ServiceState = application.state.sg
        ready = state.predictor.is_ready
        return HealthStatus(
            status="ok" if ready else "degraded",
            model_loaded=ready,
            model_version=state.predictor.model_version,
            labeled_count=state.retrainer.get_labeled_count(),
        )

    @application.post("/score", response_model=RiskPrediction)
    def score_transaction(event: TransactionEvent) -> RiskPrediction:
        state: _ServiceState = application.state.sg
        if not state.predictor.is_ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Scoring model is not loaded.",
            )
        prediction = state.predictor.predict(event)
        state.repository.insert_transaction(
            transaction_id=event.transaction_id,
            payload=event.features,
            prediction=prediction.is_fraud,
            probability=prediction.probability,
            processing_time_ms=prediction.processing_time_ms,
            model_version=prediction.model_version,
            timestamp=event.timestamp,
        )
        return prediction

    @application.post("/feedback", status_code=status.HTTP_200_OK)
    def submit_feedback(feedback: LabelFeedback) -> dict[str, str | int]:
        state: _ServiceState = application.state.sg
        updated = state.repository.update_label(
            transaction_id=feedback.transaction_id,
            actual_label=feedback.actual_label,
        )
        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Transaction '{feedback.transaction_id}' not found.",
            )
        return {
            "status": "updated",
            "transaction_id": feedback.transaction_id,
            "actual_label": feedback.actual_label,
        }

    @application.post("/retrain", response_model=RetrainResult)
    def trigger_retrain() -> JSONResponse:
        state: _ServiceState = application.state.sg
        labeled = state.retrainer.get_labeled_count()
        if not state.retrainer.should_retrain():
            result = RetrainResult(
                success=False,
                error=(
                    f"Insufficient labeled data ({labeled} labeled, "
                    f"need {state.settings.retrain_min_labels})."
                ),
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=result.model_dump(),
            )

        result = state.retrainer.run_retraining()
        if result.success:
            state.predictor.reload_model()
            return JSONResponse(status_code=status.HTTP_200_OK, content=result.model_dump())
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=result.model_dump(),
        )

    @application.post("/reload")
    def reload_model() -> dict[str, str | bool]:
        state: _ServiceState = application.state.sg
        reloaded = state.predictor.reload_model()
        return {
            "reloaded": reloaded,
            "model_version": state.predictor.model_version,
        }

    return application


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(create_app(cfg), host="0.0.0.0", port=cfg.api_port)
