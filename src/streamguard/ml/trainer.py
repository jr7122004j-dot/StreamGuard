"""Automated XGBoost retraining pipeline with imbalance handling and MLflow registration."""

from __future__ import annotations

import logging
import tempfile
import threading
from pathlib import Path

import mlflow
import mlflow.xgboost
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from streamguard.config import Settings
from streamguard.ml.features import prepare_training_frame
from streamguard.schemas import RetrainResult
from streamguard.storage.db import TransactionRepository

logger = logging.getLogger(__name__)


class RetrainingPipeline:
    """Retrains XGBoost on labeled feedback and promotes models to Production."""

    def __init__(self, repository: TransactionRepository, settings: Settings) -> None:
        self._repository = repository
        self._settings = settings
        self._lock = threading.Lock()
        self._in_progress = False

    def get_labeled_count(self) -> int:
        """Return total number of labeled transactions available."""
        return self._repository.count_labeled()

    def should_retrain(self) -> bool:
        """Check whether enough labeled samples exist and no retrain is running."""
        with self._lock:
            if self._in_progress:
                return False
        return self.get_labeled_count() >= self._settings.retrain_min_labels

    def run_retraining(self, log_to_mlflow: bool = True) -> RetrainResult:
        """Execute retraining synchronously; safe to call from a thread pool."""
        with self._lock:
            if self._in_progress:
                return RetrainResult(success=False, error="Retraining already in progress.")
            self._in_progress = True

        try:
            return self._train_and_register(log_to_mlflow=log_to_mlflow)
        except Exception as exc:
            logger.exception("Retraining failed")
            return RetrainResult(success=False, error=str(exc))
        finally:
            with self._lock:
                self._in_progress = False

    def _train_and_register(self, log_to_mlflow: bool) -> RetrainResult:
        records = self._repository.get_labeled_transactions()
        x_frame, y_series = prepare_training_frame(records)

        x_train, x_test, y_train, y_test = train_test_split(
            x_frame,
            y_series,
            test_size=0.2,
            random_state=42,
            stratify=y_series if y_series.value_counts().min() >= 2 else None,
        )

        pos_count = int((y_train == 1).sum())
        neg_count = int((y_train == 0).sum())
        scale_pos_weight = float(neg_count / max(pos_count, 1))

        params = {
            "objective": "binary:logistic",
            "max_depth": 6,
            "learning_rate": 0.05,
            "eval_metric": "aucpr",
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "scale_pos_weight": scale_pos_weight,
            "seed": 42,
        }

        dtrain = xgb.DMatrix(x_train, label=y_train)
        dtest = xgb.DMatrix(x_test, label=y_test)

        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=300,
            evals=[(dtrain, "train"), (dtest, "eval")],
            early_stopping_rounds=20,
            verbose_eval=False,
        )

        probs = booster.predict(dtest)
        preds = (probs >= self._settings.fraud_threshold).astype(int)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        }

        self._save_local_fallback(booster, self._settings.fallback_model_path)

        run_id: str | None = None
        model_version: str | None = None
        if log_to_mlflow:
            run_id, model_version = self._publish_to_mlflow(booster, params, metrics)

        return RetrainResult(
            success=True,
            run_id=run_id,
            model_version=model_version or "local-fallback",
            metrics=metrics,
        )

    @staticmethod
    def _save_local_fallback(booster: xgb.Booster, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(path))

    def _publish_to_mlflow(
        self,
        booster: xgb.Booster,
        params: dict[str, object],
        metrics: dict[str, float],
    ) -> tuple[str | None, str | None]:
        try:
            mlflow.set_tracking_uri(self._settings.mlflow_tracking_uri)
            mlflow.set_experiment(self._settings.mlflow_experiment)
            with mlflow.start_run() as run:
                run_id = run.info.run_id
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                with tempfile.TemporaryDirectory() as tmp_dir:
                    model_dir = Path(tmp_dir) / "model"
                    mlflow.xgboost.save_model(xgb_model=booster, path=str(model_dir))
                    mlflow.log_artifacts(str(model_dir), artifact_path="model")

            client = mlflow.MlflowClient(tracking_uri=self._settings.mlflow_tracking_uri)
            registered = mlflow.register_model(
                model_uri=f"runs:/{run_id}/model",
                name=self._settings.mlflow_model_name,
            )
            client.transition_model_version_stage(
                name=self._settings.mlflow_model_name,
                version=registered.version,
                stage="Production",
            )
            return run_id, f"v{registered.version}"
        except Exception as exc:
            logger.warning("MLflow publish skipped (local fallback saved): %s", exc)
            return None, None
