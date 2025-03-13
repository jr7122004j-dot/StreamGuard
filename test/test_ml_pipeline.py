"""Unit tests for feature preparation, prediction, and automated retraining."""

from __future__ import annotations

import random

import pytest
import xgboost as xgb

from streamguard.config import Settings
from streamguard.ml.features import prepare_training_frame
from streamguard.ml.predictor import XGBoostRiskPredictor
from streamguard.ml.trainer import RetrainingPipeline
from streamguard.schemas import DEFAULT_FEATURE_COLUMNS, TransactionEvent
from streamguard.storage.db import InMemoryTransactionRepository


def test_prepare_training_frame_validates_classes() -> None:
    with pytest.raises(ValueError, match="No labeled"):
        prepare_training_frame([])

    single_class = [{"payload": {"Amount": 12.0}, "actual_label": 0}]
    with pytest.raises(ValueError, match="at least one positive and one negative"):
        prepare_training_frame(single_class)


def test_predictor_scores_and_hot_swaps(
    predictor: XGBoostRiskPredictor,
    trained_booster: xgb.Booster,
) -> None:
    event = TransactionEvent(
        transaction_id="tx-score-1",
        features={col: 3.0 for col in DEFAULT_FEATURE_COLUMNS},
    )
    result = predictor.predict(event)
    assert result.transaction_id == "tx-score-1"
    assert 0.0 <= result.probability <= 1.0
    assert result.model_version == "test-v1"

    predictor.swap_model(trained_booster, "v2")
    assert predictor.model_version == "v2"


def test_retraining_pipeline_trains_and_saves_fallback(
    settings: Settings,
    repository: InMemoryTransactionRepository,
) -> None:
    rng = random.Random(7)
    for idx in range(30):
        is_fraud = 1 if idx % 5 == 0 else 0
        shift = 2.5 if is_fraud else -1.0
        payload = {col: rng.gauss(shift, 0.4) for col in DEFAULT_FEATURE_COLUMNS}
        repository.insert_transaction(
            transaction_id=f"tx-{idx}",
            payload=payload,
            prediction=is_fraud,
            probability=0.9 if is_fraud else 0.1,
            processing_time_ms=1.0,
            actual_label=is_fraud,
        )

    pipeline = RetrainingPipeline(repository=repository, settings=settings)
    assert pipeline.should_retrain() is True

    result = pipeline.run_retraining(log_to_mlflow=False)
    assert result.success is True
    assert settings.fallback_model_path.exists()
    assert "f1" in result.metrics
    assert "pr_auc" in result.metrics

    fresh_predictor = XGBoostRiskPredictor(settings=settings, auto_load=True)
    assert fresh_predictor.is_ready is True
    assert fresh_predictor.model_version == "local-fallback"
