"""Kafka/Redpanda transaction stream producer and synthetic event generator."""

from __future__ import annotations

import argparse
import contextlib
import logging
import random
import threading
import uuid
from pathlib import Path

import pandas as pd
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic  # type: ignore[attr-defined]

from streamguard.config import Settings, get_settings
from streamguard.schemas import DEFAULT_FEATURE_COLUMNS, TransactionEvent

logger = logging.getLogger(__name__)


def ensure_topic_exists(bootstrap_servers: str, topic: str) -> None:
    """Create the Kafka topic if it does not already exist."""
    try:
        admin = AdminClient({"bootstrap.servers": bootstrap_servers})
        futures = admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
        for fut in futures.values():
            with contextlib.suppress(Exception):
                fut.result(timeout=5)
    except Exception as exc:
        logger.debug("Topic creation check skipped for %s: %s", topic, exc)


class TransactionSource:
    """Provides transaction events from a CSV file or realistic synthetic distributions."""

    def __init__(self, csv_path: Path | None = None, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._df: pd.DataFrame | None = None
        if csv_path is not None and csv_path.exists():
            raw = pd.read_csv(csv_path)
            self._df = self._balance_sample(raw, seed=seed)

    @staticmethod
    def _balance_sample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
        if "Class" not in df.columns:
            return df
        fraud = df[df["Class"] == 1]
        legit = df[df["Class"] == 0]
        if fraud.empty or legit.empty:
            return df
        n_legit = min(len(legit), len(fraud) * 5)
        sampled_legit = legit.sample(n=n_legit, random_state=seed)
        return pd.concat([fraud, sampled_legit]).sample(frac=1.0, random_state=seed)

    def next_event(self, fraud_only: bool = False, fraud_bias: float = 0.05) -> TransactionEvent:
        """Generate or sample the next TransactionEvent."""
        if self._df is not None and not self._df.empty:
            pool = (
                self._df[self._df["Class"] == 1]
                if fraud_only and "Class" in self._df.columns
                else self._df
            )
            row = pool.sample(n=1).iloc[0]
            features = {
                col: float(row[col]) for col in DEFAULT_FEATURE_COLUMNS if col in row.index
            }
            return TransactionEvent(transaction_id=str(row.name), features=features)

        is_fraud_like = True if fraud_only else (self._rng.random() < fraud_bias)
        shift = 2.4 if is_fraud_like else 0.0
        features = {
            f"V{i}": round(self._rng.gauss(shift if i % 4 == 0 else 0.0, 1.2), 5)
            for i in range(1, 29)
        }
        features["Amount"] = round(
            self._rng.uniform(150.0, 2500.0) if is_fraud_like else self._rng.uniform(2.0, 250.0),
            2,
        )
        return TransactionEvent(transaction_id=str(uuid.uuid4()), features=features)


class KafkaTransactionProducer:
    """Streams serialized TransactionEvent payloads into Kafka/Redpanda."""

    def __init__(self, settings: Settings, source: TransactionSource | None = None) -> None:
        self._settings = settings
        self._source = source or TransactionSource()
        self._producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers})
        self._stop_event = threading.Event()
        ensure_topic_exists(
            settings.kafka_bootstrap_servers,
            settings.kafka_topic_transactions,
        )

    def publish_event(self, event: TransactionEvent) -> None:
        """Publish a single TransactionEvent to the configured Kafka topic."""
        self._producer.produce(
            topic=self._settings.kafka_topic_transactions,
            key=event.transaction_id,
            value=event.model_dump_json().encode("utf-8"),
        )
        self._producer.flush(timeout=2)

    def _worker_loop(self, interval_ms: int, fraud_only: bool) -> None:
        while not self._stop_event.is_set():
            event = self._source.next_event(fraud_only=fraud_only)
            try:
                self.publish_event(event)
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.warning("Producer worker error: %s", exc)
            self._stop_event.wait(timeout=interval_ms / 1000.0)

    def run(
        self,
        interval_ms: int = 250,
        workers: int = 1,
        fraud_only: bool = False,
    ) -> None:
        """Continuously stream events using one or more worker threads until stopped."""
        logger.info(
            "Streaming transactions to %s (%s) with %d worker(s)",
            self._settings.kafka_topic_transactions,
            self._settings.kafka_bootstrap_servers,
            workers,
        )
        threads = [
            threading.Thread(
                target=self._worker_loop,
                args=(interval_ms, fraud_only),
                daemon=True,
            )
            for _ in range(max(1, workers))
        ]
        for thread in threads:
            thread.start()
        try:
            while not self._stop_event.wait(timeout=1.0):
                pass
        except KeyboardInterrupt:
            logger.info("Producer interrupted; shutting down.")
        finally:
            self.close()

    def close(self) -> None:
        self._stop_event.set()
        self._producer.flush(timeout=3)


def main() -> None:
    """CLI entrypoint for streaming transactions into Kafka."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="StreamGuard Kafka transaction producer.")
    parser.add_argument("--interval-ms", type=int, default=250, help="Delay between events (ms)")
    parser.add_argument("--workers", type=int, default=1, help="Number of producer threads")
    parser.add_argument("--csv-path", type=Path, default=None, help="Optional creditcard.csv path")
    parser.add_argument("--fraud-only", action="store_true", help="Emit only fraud-like events")
    args = parser.parse_args()

    cfg = get_settings()
    source = TransactionSource(csv_path=args.csv_path)
    KafkaTransactionProducer(cfg, source=source).run(
        interval_ms=args.interval_ms,
        workers=args.workers,
        fraud_only=args.fraud_only,
    )


if __name__ == "__main__":
    main()
