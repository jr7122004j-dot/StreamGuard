"""Transaction persistence abstractions and PostgreSQL/in-memory implementations."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from streamguard.config import Settings

logger = logging.getLogger(__name__)


class TransactionRepository(ABC):
    """Abstract repository for storing and querying scored transactions."""

    @abstractmethod
    def insert_transaction(
        self,
        transaction_id: str,
        payload: dict[str, float],
        prediction: int,
        probability: float,
        processing_time_ms: float,
        model_version: str = "untracked",
        timestamp: datetime | None = None,
        actual_label: int | None = None,
    ) -> None:
        """Persist a scored transaction record."""

    @abstractmethod
    def get_transactions(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Retrieve transactions ordered newest-first."""

    @abstractmethod
    def get_labeled_transactions(self) -> list[dict[str, Any]]:
        """Retrieve only transactions that have a ground-truth label."""

    @abstractmethod
    def update_label(self, transaction_id: str, actual_label: int) -> bool:
        """Attach a ground-truth fraud label (0 or 1) to an existing transaction."""

    @abstractmethod
    def count_labeled(self) -> int:
        """Return the number of transactions with a ground-truth label."""

    @abstractmethod
    def clear_transactions(self) -> None:
        """Delete all stored transactions (useful for local resets)."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying database resources."""


class PostgresTransactionRepository(TransactionRepository):
    """PostgreSQL-backed transaction repository using psycopg2."""

    def __init__(self, settings: Settings) -> None:
        self._conn = psycopg2.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            database=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
        )
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    id SERIAL PRIMARY KEY,
                    transaction_id VARCHAR(255) NOT NULL,
                    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
                    payload JSONB NOT NULL,
                    prediction INT NOT NULL,
                    probability DOUBLE PRECISION NOT NULL,
                    processing_time_ms DOUBLE PRECISION NOT NULL,
                    model_version VARCHAR(64) NOT NULL DEFAULT 'untracked',
                    actual_label INT DEFAULT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_transactions_tx_id
                    ON transactions (transaction_id);
                CREATE INDEX IF NOT EXISTS idx_transactions_created_at
                    ON transactions (created_at DESC);
                """
            )
        self._conn.commit()

    def insert_transaction(
        self,
        transaction_id: str,
        payload: dict[str, float],
        prediction: int,
        probability: float,
        processing_time_ms: float,
        model_version: str = "untracked",
        timestamp: datetime | None = None,
        actual_label: int | None = None,
    ) -> None:
        ts = timestamp or datetime.now(UTC)
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO transactions (
                    transaction_id, created_at, payload, prediction,
                    probability, processing_time_ms, model_version, actual_label
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    transaction_id,
                    ts,
                    json.dumps(payload),
                    prediction,
                    probability,
                    processing_time_ms,
                    model_version,
                    actual_label,
                ),
            )
        self._conn.commit()

    def get_transactions(self, limit: int | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM transactions ORDER BY created_at DESC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT %s"
            params = (limit,)
        with self._conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            return [dict(row) for row in cur.fetchall()]

    def get_labeled_transactions(self) -> list[dict[str, Any]]:
        with self._conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM transactions WHERE actual_label IS NOT NULL ORDER BY created_at ASC"
            )
            return [dict(row) for row in cur.fetchall()]

    def update_label(self, transaction_id: str, actual_label: int) -> bool:
        with self._conn.cursor() as cur:
            cur.execute(
                "UPDATE transactions SET actual_label = %s WHERE transaction_id = %s",
                (actual_label, transaction_id),
            )
            updated = bool(cur.rowcount > 0)
        self._conn.commit()
        return updated

    def count_labeled(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM transactions WHERE actual_label IS NOT NULL")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def clear_transactions(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM transactions")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class InMemoryTransactionRepository(TransactionRepository):
    """Thread-safe-enough in-memory repository for offline testing and local dev."""

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def insert_transaction(
        self,
        transaction_id: str,
        payload: dict[str, float],
        prediction: int,
        probability: float,
        processing_time_ms: float,
        model_version: str = "untracked",
        timestamp: datetime | None = None,
        actual_label: int | None = None,
    ) -> None:
        self._rows.append(
            {
                "id": len(self._rows) + 1,
                "transaction_id": transaction_id,
                "created_at": timestamp or datetime.now(UTC),
                "payload": dict(payload),
                "prediction": int(prediction),
                "probability": float(probability),
                "processing_time_ms": float(processing_time_ms),
                "model_version": model_version,
                "actual_label": actual_label,
            }
        )

    def get_transactions(self, limit: int | None = None) -> list[dict[str, Any]]:
        ordered = list(reversed(self._rows))
        return ordered[:limit] if limit is not None else ordered

    def get_labeled_transactions(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows if r["actual_label"] is not None]

    def update_label(self, transaction_id: str, actual_label: int) -> bool:
        updated = False
        for row in self._rows:
            if row["transaction_id"] == transaction_id:
                row["actual_label"] = int(actual_label)
                updated = True
        return updated

    def count_labeled(self) -> int:
        return sum(1 for r in self._rows if r["actual_label"] is not None)

    def clear_transactions(self) -> None:
        self._rows.clear()

    def close(self) -> None:
        pass
