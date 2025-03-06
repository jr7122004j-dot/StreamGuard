"""Shared pytest fixtures for StreamGuard."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import pytest
import xgboost as xgb

from streamguard.config import Settings
from streamguard.ml.predictor import XGBoostRiskPredictor
from streamguard.schemas import DEFAULT_FEATURE_COLUMNS
from streamguard.storage.db import InMemoryTransactionRepository


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Provide isolated test settings using a temporary data directory."""
    return Settings(
        data_dir=tmp_path,
        retrain_min_labels=20,
        mlflow_tracking_uri="http://127.0.0.1:59999",
    )


@pytest.fixture
def repository() -> InMemoryTransactionRepository:
    """Provide an in-memory transaction repository."""
    return InMemoryTransactionRepository()


@pytest.fixture
def trained_booster() -> xgb.Booster:
    """Train a lightweight XGBoost booster on synthetic separable data."""
    rng = random.Random(42)
    rows: list[dict[str, float]] = []
    labels: list[int] = []
    for i in range(60):
        is_fraud = 1 if i % 5 == 0 else 0
        shift = 3.0 if is_fraud else -1.0
        row = {col: rng.gauss(shift, 0.5) for col in DEFAULT_FEATURE_COLUMNS}
        rows.append(row)
        labels.append(is_fraud)

    dtrain = xgb.DMatrix(pd.DataFrame(rows), label=labels)
    return xgb.train(
        params={"objective": "binary:logistic", "max_depth": 3, "seed": 42},
        dtrain=dtrain,
        num_boost_round=10,
    )


@pytest.fixture
def predictor(settings: Settings, trained_booster: xgb.Booster) -> XGBoostRiskPredictor:
    """Provide a ready-to-score XGBoostRiskPredictor."""
    return XGBoostRiskPredictor(
        settings=settings,
        booster=trained_booster,
        version="test-v1",
        auto_load=False,
    )
