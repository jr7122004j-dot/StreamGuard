"""Real-time Kafka scoring consumer with periodic automated retraining."""

from __future__ import annotations

import asyncio
import json
import logging

from confluent_kafka import Consumer

from streamguard.config import Settings, get_settings
from streamguard.ml.predictor import RiskPredictor, XGBoostRiskPredictor
from streamguard.ml.trainer import RetrainingPipeline
from streamguard.schemas import RiskPrediction, TransactionEvent
from streamguard.storage.db import PostgresTransactionRepository, TransactionRepository
from streamguard.streaming.producer import ensure_topic_exists

logger = logging.getLogger(__name__)


class StreamScoringWorker:
    """Consumes transactions from Kafka, scores them, and persists results."""

    def __init__(
        self,
        settings: Settings,
        repository: TransactionRepository,
        predictor: RiskPredictor,
        retrainer: RetrainingPipeline,
        consumer: Consumer | None = None,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._predictor = predictor
        self._retrainer = retrainer
        self._consumer = consumer

    def _ensure_consumer(self) -> Consumer:
        if self._consumer is None:
            ensure_topic_exists(
                self._settings.kafka_bootstrap_servers,
                self._settings.kafka_topic_transactions,
            )
            consumer = Consumer(
                {
                    "bootstrap.servers": self._settings.kafka_bootstrap_servers,
                    "group.id": self._settings.kafka_group_id,
                    "auto.offset.reset": "earliest",
                }
            )
            consumer.subscribe([self._settings.kafka_topic_transactions])
            self._consumer = consumer
        return self._consumer

    def handle_payload(self, raw_payload: bytes | str) -> RiskPrediction:
        """Decode, score, and persist a single Kafka message payload."""
        decoded = raw_payload.decode("utf-8") if isinstance(raw_payload, bytes) else raw_payload
        event = TransactionEvent.model_validate(json.loads(decoded))

        try:
            prediction = self._predictor.predict(event)
        except Exception:
            self._predictor.reload_model()
            prediction = self._predictor.predict(event)

        self._repository.insert_transaction(
            transaction_id=event.transaction_id,
            payload=event.features,
            prediction=prediction.is_fraud,
            probability=prediction.probability,
            processing_time_ms=prediction.processing_time_ms,
            model_version=prediction.model_version,
            timestamp=event.timestamp,
        )
        return prediction

    async def consume_loop(self) -> None:
        """Continuously poll Kafka and score incoming transaction events."""
        consumer = self._ensure_consumer()
        while True:
            msg = await asyncio.to_thread(consumer.poll, 1.0)
            if msg is None:
                continue
            if msg.error():
                logger.warning("Kafka consumer error: %s", msg.error())
                continue
            raw_value = msg.value()
            if raw_value is None:
                continue
            try:
                prediction = self.handle_payload(raw_value)
                logger.debug(
                    "Scored tx=%s fraud=%s prob=%.4f (%.3f ms)",
                    prediction.transaction_id,
                    prediction.is_fraud,
                    prediction.probability,
                    prediction.processing_time_ms,
                )
            except Exception as exc:
                logger.exception("Failed processing message: %s", exc)

    async def retrain_loop(self) -> None:
        """Periodically check labeled count and hot-swap the model after retraining."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(self._settings.retrain_interval_seconds)
            if not self._retrainer.should_retrain():
                continue
            logger.info("Label threshold reached; starting automated retraining.")
            result = await loop.run_in_executor(None, self._retrainer.run_retraining)
            if result.success:
                self._predictor.reload_model()
                logger.info("Hot-swapped predictor to %s", self._predictor.model_version)
            else:
                logger.warning("Automated retraining failed: %s", result.error)

    async def run(self) -> None:
        """Run consumer and periodic retraining concurrently until cancelled."""
        try:
            await asyncio.gather(self.consume_loop(), self.retrain_loop())
        finally:
            self.close()

    def close(self) -> None:
        if self._consumer is not None:
            self._consumer.close()
        self._repository.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = get_settings()
    repo = PostgresTransactionRepository(cfg)
    predictor = XGBoostRiskPredictor(cfg)
    retrainer = RetrainingPipeline(repository=repo, settings=cfg)
    worker = StreamScoringWorker(
        settings=cfg,
        repository=repo,
        predictor=predictor,
        retrainer=retrainer,
    )
    asyncio.run(worker.run())
