# Changelog

All notable changes to **StreamGuard** will be documented in this file.

## [0.1.0] - 2025-03-25
### Added
- Initial release of the StreamGuard event-driven transaction risk scoring and MLOps pipeline.
- Kafka/Redpanda transaction stream producer and real-time scoring consumer.
- XGBoost training pipeline with imbalance handling (`scale_pos_weight`) and MLflow model registry integration.
- FastAPI service for real-time scoring, health checks, and automated zero-downtime model hot-swapping.
- PostgreSQL persistence for scored transactions, feedback labels, and model metadata.
- Streamlit monitoring dashboard and Docker Compose deployment.
