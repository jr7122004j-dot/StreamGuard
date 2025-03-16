"""Offline tests for streaming, delayed labeling, dashboard metrics, and FastAPI."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from streamguard.api.app import create_app
from streamguard.config import Settings
from streamguard.dashboard.app import compute_dashboard_metrics, load_transactions_frame
from streamguard.ml.predictor import XGBoostRiskPredictor
from streamguard.ml.trainer import RetrainingPipeline
from streamguard.schemas import DEFAULT_FEATURE_COLUMNS
from streamguard.storage.db import InMemoryTransactionRepository
from streamguard.streaming.consumer import StreamScoringWorker
from streamguard.streaming.labeler import label_unlabeled_transactions
from streamguard.streaming.producer import TransactionSource


def test_transaction_source_and_worker_handle_payload(
    settings: Settings,
    repository: InMemoryTransactionRepository,
    predictor: XGBoostRiskPredictor,
) -> None:
    source = TransactionSource(seed=123)
    event = source.next_event()
    assert set(DEFAULT_FEATURE_COLUMNS).issubset(event.features.keys())

    fraud_event = source.next_event(fraud_only=True)
    assert fraud_event.features["Amount"] >= 150.0

    retrainer = RetrainingPipeline(repository=repository, settings=settings)
    worker = StreamScoringWorker(
        settings=settings,
        repository=repository,
        predictor=predictor,
        retrainer=retrainer,
    )

    prediction = worker.handle_payload(event.model_dump_json())
    assert prediction.transaction_id == event.transaction_id
    assert len(repository.get_transactions()) == 1


def test_delayed_labeler_respects_min_age_and_csv(
    tmp_path: Path,
    repository: InMemoryTransactionRepository,
) -> None:
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"Class": [0, 1]}).to_csv(csv_path, index=False)

    old_ts = datetime.now(UTC) - timedelta(seconds=120)
    fresh_ts = datetime.now(UTC)

    repository.insert_transaction("0", {"Amount": 12.0}, 0, 0.1, 1.0, timestamp=old_ts)
    repository.insert_transaction("1", {"Amount": 900.0}, 1, 0.9, 1.1, timestamp=old_ts)
    repository.insert_transaction("tx-new", {"Amount": 50.0}, 0, 0.2, 1.0, timestamp=fresh_ts)

    labeled = label_unlabeled_transactions(
        repository=repository,
        min_age_seconds=60,
        csv_path=csv_path,
    )
    assert labeled == 2
    assert repository.count_labeled() == 2


def test_dashboard_metrics_and_frame_loading(repository: InMemoryTransactionRepository) -> None:
    empty_metrics = compute_dashboard_metrics(load_transactions_frame(repository))
    assert empty_metrics["total"] == 0
    assert empty_metrics["tps"] == 0.0

    t0 = datetime(2025, 2, 1, 12, 0, 0, tzinfo=UTC)
    repository.insert_transaction("tx-1", {"Amount": 20.0}, 0, 0.1, 1.5, timestamp=t0)
    repository.insert_transaction(
        "tx-2",
        {"Amount": 800.0},
        1,
        0.9,
        2.5,
        timestamp=t0 + timedelta(seconds=2),
    )
    frame = load_transactions_frame(repository)
    metrics = compute_dashboard_metrics(frame)
    assert metrics["total"] == 2
    assert metrics["flagged"] == 1
    assert metrics["fraud_rate"] == 50.0
    assert metrics["tps"] == 0.5


def test_fastapi_lifecycle_endpoints(
    settings: Settings,
    repository: InMemoryTransactionRepository,
    predictor: XGBoostRiskPredictor,
) -> None:
    app = create_app(settings=settings, repository=repository, predictor=predictor)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        score_resp = client.post(
            "/score",
            json={
                "transaction_id": "api-tx-1",
                "features": {col: 2.5 for col in DEFAULT_FEATURE_COLUMNS},
            },
        )
        assert score_resp.status_code == 200
        assert score_resp.json()["transaction_id"] == "api-tx-1"

        fb_resp = client.post(
            "/feedback",
            json={"transaction_id": "api-tx-1", "actual_label": 1},
        )
        assert fb_resp.status_code == 200
        assert repository.count_labeled() == 1

        missing_fb = client.post(
            "/feedback",
            json={"transaction_id": "does-not-exist", "actual_label": 0},
        )
        assert missing_fb.status_code == 404

        retrain_early = client.post("/retrain")
        assert retrain_early.status_code == 400

        rng = random.Random(99)
        for i in range(25):
            label = 1 if i % 5 == 0 else 0
            shift = 2.0 if label else -1.0
            repository.insert_transaction(
                transaction_id=f"seed-{i}",
                payload={col: rng.gauss(shift, 0.5) for col in DEFAULT_FEATURE_COLUMNS},
                prediction=label,
                probability=0.8 if label else 0.1,
                processing_time_ms=1.1,
                actual_label=label,
            )

        retrain_ok = client.post("/retrain")
        assert retrain_ok.status_code == 200
        assert retrain_ok.json()["success"] is True

        reload_resp = client.post("/reload")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"] is True
