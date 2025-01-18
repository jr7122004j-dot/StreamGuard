"""Real-time XGBoost risk predictor with thread-safe zero-downtime hot-swapping."""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import mlflow
import mlflow.xgboost
import xgboost as xgb

from streamguard.config import Settings
from streamguard.ml.features import extract_feature_dataframe
from streamguard.schemas import (
    DEFAULT_FEATURE_COLUMNS,
    RiskPrediction,
    TransactionEvent,
    classify_risk_tier,
)

logger = logging.getLogger(__name__)


def _to_probability(raw_score: float) -> float:
    """Clamp or sigmoid-transform a raw XGBoost output into [0, 1]."""
    if 0.0 <= raw_score <= 1.0:
        return raw_score
    return 1.0 / (1.0 + math.exp(-raw_score))


class RiskPredictor(ABC):
    """Abstract interface for transaction risk scoring."""

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        """Whether a trained model is currently loaded."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Identifier of the active model version."""

    @abstractmethod
    def predict(self, event: TransactionEvent, threshold: float = 0.5) -> RiskPrediction:
        """Score a single transaction event."""

    @abstractmethod
    def reload_model(self) -> bool:
        """Hot-swap the active model from MLflow or local fallback."""


class XGBoostRiskPredictor(RiskPredictor):
    """Thread-safe XGBoost predictor supporting MLflow registry hot-reloading."""

    def __init__(
        self,
        settings: Settings,
        booster: xgb.Booster | None = None,
        version: str = "untracked",
        auto_load: bool = True,
    ) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._booster: xgb.Booster | None = booster
        self._version = version

        if self._booster is None and auto_load:
            self.reload_model()

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._booster is not None

    @property
    def model_version(self) -> str:
        with self._lock:
            return self._version

    def swap_model(self, booster: xgb.Booster, version: str) -> None:
        """Atomically replace the in-memory booster without dropping requests."""
        with self._lock:
            self._booster = booster
            self._version = version

    def predict(
        self,
        event: TransactionEvent,
        threshold: float | None = None,
    ) -> RiskPrediction:
        """Score a single transaction and return a structured RiskPrediction."""
        cutoff = self._settings.fraud_threshold if threshold is None else threshold
        features_df = extract_feature_dataframe([event], DEFAULT_FEATURE_COLUMNS)
        dmatrix = xgb.DMatrix(features_df)

        with self._lock:
            if self._booster is None:
                raise RuntimeError("No XGBoost model is currently loaded.")
            booster = self._booster
            active_version = self._version

        start = time.perf_counter()
        raw_output = float(booster.predict(dmatrix)[0])
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        probability = round(_to_probability(raw_output), 4)
        is_fraud = 1 if probability >= cutoff else 0

        return RiskPrediction(
            transaction_id=event.transaction_id,
            is_fraud=is_fraud,
            probability=probability,
            risk_tier=classify_risk_tier(probability),
            processing_time_ms=round(elapsed_ms, 4),
            model_version=active_version,
        )

    def reload_model(self) -> bool:
        """Load the Production model from MLflow, falling back to local JSON."""
        loaded = self._load_from_mlflow()
        if loaded is not None:
            booster, version = loaded
            self.swap_model(booster, version)
            logger.info("Hot-swapped model from MLflow (%s)", version)
            return True

        fallback = self._load_from_file(self._settings.fallback_model_path)
        if fallback is not None:
            self.swap_model(fallback, "local-fallback")
            logger.info("Loaded model from local fallback %s", self._settings.fallback_model_path)
            return True

        logger.warning("Could not load model from MLflow or local fallback.")
        return False

    def _load_from_mlflow(self) -> tuple[xgb.Booster, str] | None:
        try:
            mlflow.set_tracking_uri(self._settings.mlflow_tracking_uri)
            model_uri = f"models:/{self._settings.mlflow_model_name}/Production"
            booster = mlflow.xgboost.load_model(model_uri)
            client = mlflow.MlflowClient(tracking_uri=self._settings.mlflow_tracking_uri)
            versions = client.get_latest_versions(
                self._settings.mlflow_model_name,
                stages=["Production"],
            )
            version_tag = f"v{versions[0].version}" if versions else "production"
            return booster, version_tag
        except Exception as exc:
            logger.debug("MLflow model load skipped: %s", exc)
            return None

    @staticmethod
    def _load_from_file(path: Path) -> xgb.Booster | None:
        if not path.exists():
            return None
        try:
            booster = xgb.Booster()
            booster.load_model(str(path))
            return booster
        except Exception as exc:
            logger.warning("Failed to load fallback model at %s: %s", path, exc)
            return None
