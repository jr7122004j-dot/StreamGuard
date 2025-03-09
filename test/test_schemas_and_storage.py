"""Unit tests for schemas and repository implementations."""

from __future__ import annotations

from streamguard.schemas import DEFAULT_FEATURE_COLUMNS, TransactionEvent, classify_risk_tier
from streamguard.storage.db import InMemoryTransactionRepository


def test_transaction_event_extracts_ordered_features() -> None:
    event = TransactionEvent(
        transaction_id="tx-1",
        features={"V1": 1.25, "Amount": 99.5},
    )
    row = event.to_feature_row()
    assert list(row.keys()) == list(DEFAULT_FEATURE_COLUMNS)
    assert row["V1"] == 1.25
    assert row["V2"] == 0.0
    assert row["Amount"] == 99.5


def test_classify_risk_tier_boundaries() -> None:
    assert classify_risk_tier(0.10) == "low"
    assert classify_risk_tier(0.35) == "medium"
    assert classify_risk_tier(0.74) == "medium"
    assert classify_risk_tier(0.75) == "high"


def test_in_memory_repository_crud(repository: InMemoryTransactionRepository) -> None:
    repository.insert_transaction("tx-a", {"Amount": 10.0}, 0, 0.05, 1.2, model_version="v1")
    repository.insert_transaction("tx-b", {"Amount": 500.0}, 1, 0.91, 1.5, model_version="v1")

    txs = repository.get_transactions()
    assert [t["transaction_id"] for t in txs] == ["tx-b", "tx-a"]
    assert repository.count_labeled() == 0

    assert repository.update_label("tx-b", 1) is True
    assert repository.update_label("missing", 0) is False
    assert repository.count_labeled() == 1
    assert len(repository.get_labeled_transactions()) == 1

    repository.clear_transactions()
    assert repository.get_transactions() == []
